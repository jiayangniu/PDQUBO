"""
sgd_experiment.py

Run custom SGD-based feature selection experiments via a heuristic SGDSampler.
Paths in the example configuration are placeholders; replace them with actual directories or add argument parsing.
"""

import itertools
import random
from pathlib import Path

import dimod
import numpy as np
import pandas as pd
from tqdm import tqdm


class SGDSampler:
    """Heuristic sampler using coordinate-wise gradient updates."""
    def __init__(self, max_iter=2000):
        self.max_iter = max_iter

    def sample(self, bqm, initial_state=None):
        """Run SGD-like iterations on binary variables."""
        state = (
            {v: random.choice([0, 1]) for v in bqm.variables}
            if initial_state is None else initial_state.copy()
        )
        for _ in range(self.max_iter):
            for v in bqm.variables:
                grad = bqm.get_linear(v) + sum(
                    bqm.get_quadratic(v, u) * state[u] for u, _ in bqm.adj[v]
                )
                state[v] = 0 if grad > 0 else 1
        return state, bqm.energy(state)


def mutual_information_bqm(features, metric_matrix):
    """Construct a BQM from a mutual information matrix."""
    bqm = dimod.BinaryQuadraticModel(dimod.BINARY)
    # linear biases
    for i in features:
        bqm.add_variable(i, -metric_matrix[i, i])
    # quadratic biases
    for i, j in itertools.permutations(features, 2):
        bqm.add_interaction(i, j, -metric_matrix[i, j])
    return bqm


def maximum_energy_delta(bqm):
    """Compute penalty: max(|linear| + sum(|quadratic|))."""
    return max(
        abs(bqm.get_linear(v))
        + sum(abs(bqm.get_quadratic(v, u)) for u, _ in bqm.iter_neighborhood(v))
        for v in bqm.variables
    )


def run_sgd_experiment(config):
    """Execute SGD experiments based on configuration dict.

    config fields:
      - baseline (bool): True→use only CQFS; else use nDCG, recall, hit
      - metrics_paths (dict): placeholder paths for metrics
      - item_features_shape (int)
      - k_values (list[int])
      - num_runs_unconstrained (int)
      - num_runs_constrained (int)
      - save_path (str)
      - is_nn (bool)
    """
    # Load metrics
    metrics = {}
    if config['baseline']:
        mat = np.loadtxt(config['metrics_paths']['CQFS'], delimiter=',')
        metrics['CQFS'] = mat
    else:
        metrics['nDCG']   = np.loadtxt(config['metrics_paths']['nDCG'])
        metrics['recall'] = np.loadtxt(config['metrics_paths']['recall'])
        metrics['hit']    = np.loadtxt(config['metrics_paths']['hit'])

    sampler = SGDSampler(max_iter=config.get('max_iter', 2000))
    results = []
    features = list(range(config['item_features_shape']))

    for name, mat in metrics.items():
        bqm = mutual_information_bqm(features, mat)
        penalty = maximum_energy_delta(bqm)

        # unconstrained runs
        for run in range(1, config['num_runs_unconstrained'] + 1):
            state, energy = sampler.sample(bqm)
            S0 = [v for v, bit in state.items() if bit == 0]
            S1 = [v for v, bit in state.items() if bit == 1]
            selected = S1 if config['is_nn'] else S0
            results.append({'metric': name, 'k': None, 'run': run, 'selected': selected, 'energy': energy})

        # constrained runs
        for k in config.get('k_values', []):
            for run in range(1, config['num_runs_constrained'] + 1):
                kbqm = dimod.generators.combinations(bqm.variables, k, strength=penalty)
                kbqm.update(bqm)
                state, energy = sampler.sample(kbqm)
                S0 = [v for v, bit in state.items() if bit == 0]
                S1 = [v for v, bit in state.items() if bit == 1]
                selected = S1 if config['is_nn'] else S0
                results.append({'metric': name, 'k': k, 'run': run, 'selected': selected, 'energy': energy})

    # save to CSV
    df = pd.DataFrame(results)
    out = Path(config['save_path'])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"SGD Results saved to {out}")


if __name__ == '__main__':
    example_config = {
        'baseline': True,
        'metrics_paths': {
            'CQFS': '<METRICS_DIR>/CQFS.csv',
            'nDCG':    '<METRICS_DIR>/nDCG.txt',
            'recall':  '<METRICS_DIR>/recall.txt',
            'hit':     '<METRICS_DIR>/hit.txt'
        },
        'item_features_shape':     150,
        'k_values':               [130, 135, 140, 145],
        'num_runs_unconstrained': 5,
        'num_runs_constrained':   5,
        'max_iter':               2000,
        'save_path':              '<OUTPUT_DIR>/sgd_results.csv',
        'is_nn':                  False
    }
    run_sgd_experiment(example_config)