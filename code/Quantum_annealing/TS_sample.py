#!/usr/bin/env python3
"""
ts_experiment.py

Run Tabu Search-based feature selection experiments using a custom TSSampler.
Paths in the example configuration are placeholders; replace them with actual directories or integrate an argument parser.
"""

import itertools
import random
from pathlib import Path

import dimod
import numpy as np
import pandas as pd
from tqdm import tqdm


class TSSampler:
    """Tabu Search sampler with fixed tenure and iteration limits."""
    def __init__(self, max_iter: int = 2000, tabu_tenure: int = 10):
        self.max_iter = max_iter
        self.tabu_tenure = tabu_tenure

    def sample(self, bqm, initial_state=None):
        """Perform Tabu Search on the BQM and return best solution and energy."""
        # initialize
        state = (
            {v: random.choice([0, 1]) for v in bqm.variables}
            if initial_state is None else initial_state.copy()
        )
        best = state.copy()
        best_energy = bqm.energy(best)
        tabu_list = []

        for _ in range(self.max_iter):
            neighbors = []
            # generate neighbors by flipping each var
            for v in bqm.variables:
                neigh = state.copy()
                neigh[v] ^= 1
                neighbors.append((neigh, v))

            # select best non-tabu neighbor (or aspiration)
            candidate, cand_var, cand_energy = None, None, float('inf')
            for neigh, var in neighbors:
                energy = bqm.energy(neigh)
                if (var not in tabu_list or energy < best_energy) and energy < cand_energy:
                    candidate, cand_var, cand_energy = neigh, var, energy

            if candidate is None:
                break
            # move
            state = candidate
            # update tabu
            tabu_list.append(cand_var)
            if len(tabu_list) > self.tabu_tenure:
                tabu_list.pop(0)
            # update best
            if cand_energy < best_energy:
                best, best_energy = candidate.copy(), cand_energy

        return best, best_energy


def mutual_information_bqm(features, metric_matrix):
    """Construct a BQM from a mutual information matrix."""
    bqm = dimod.BinaryQuadraticModel(dimod.BINARY)
    for i in features:
        bqm.add_variable(i, -metric_matrix[i, i])
    for i, j in itertools.permutations(features, 2):
        bqm.add_interaction(i, j, -metric_matrix[i, j])
    return bqm


def maximum_energy_delta(bqm):
    """Compute penalty: max(|linear| + sum of |quadratic|)."""
    return max(
        abs(bqm.get_linear(v))
        + sum(abs(bqm.get_quadratic(v, u)) for u, _ in bqm.iter_neighborhood(v))
        for v in bqm.variables
    )


def run_ts_experiment(config):
    """Execute Tabu Search experiments based on configuration dict.

    config fields:
      - baseline (bool): True→use only CQFS; else use nDCG, recall, hit
      - metrics_paths (dict): placeholder paths for metrics
      - item_features_shape (int)
      - k_values (list[int])
      - num_runs_unconstrained (int)
      - num_runs_constrained (int)
      - max_iter (int)
      - tabu_tenure (int)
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

    sampler = TSSampler(max_iter=config.get('max_iter', 2000), tabu_tenure=config.get('tabu_tenure', 10))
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
            # update penalty-enforced BQM
            for run in range(1, config['num_runs_constrained'] + 1):
                kbqm = dimod.generators.combinations(bqm.variables, k, strength=penalty)
                kbqm.update(bqm)
                state, energy = sampler.sample(kbqm)
                S0 = [v for v, bit in state.items() if bit == 0]
                S1 = [v for v, bit in state.items() if bit == 1]
                selected = S1 if config['is_nn'] else S0
                results.append({'metric': name, 'k': k, 'run': run, 'selected': selected, 'energy': energy})

    # save results
    df = pd.DataFrame(results)
    out = Path(config['save_path'])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"TS Results saved to {out}")


if __name__ == '__main__':
    example_config = {
        'baseline': True,
        'metrics_paths': {
            'CQFS':  '<METRICS_DIR>/CQFS.csv',
            'nDCG':  '<METRICS_DIR>/nDCG.txt',
            'recall':'<METRICS_DIR>/recall.txt',
            'hit':   '<METRICS_DIR>/hit.txt'
        },
        'item_features_shape':     150,
        'k_values':               [130, 135, 140, 145],
        'num_runs_unconstrained': 5,
        'num_runs_constrained':   5,
        'max_iter':               2000,
        'tabu_tenure':            11,
        'save_path':              '<OUTPUT_DIR>/ts_results.csv',
        'is_nn':                  False
    }
    run_ts_experiment(example_config)