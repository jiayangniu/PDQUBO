"""
simulated_annealing_experiment.py

Run simulated annealing-based feature selection experiments using Neal's SimulatedAnnealingSampler.
Paths in the example configuration are placeholders; replace with actual directories or integrate an argument parser.
"""

import itertools
from pathlib import Path

import dimod
import numpy as np
import pandas as pd
from neal import SimulatedAnnealingSampler
from tqdm import tqdm


def mutual_information_bqm(features, metric_matrix):
    """Construct a BQM based on a mutual information matrix."""
    bqm = dimod.BinaryQuadraticModel(dimod.BINARY)
    # Linear biases (negative diagonal)
    for i in features:
        bqm.add_variable(i, -metric_matrix[i, i])
    # Quadratic biases (negative off-diagonals)
    for i, j in itertools.permutations(features, 2):
        bqm.add_interaction(i, j, -metric_matrix[i, j])
    return bqm


def maximum_energy_delta(bqm):
    """Compute penalty strength: max(|linear| + sum of |quadratic neighbors|)."""
    return max(
        abs(bqm.get_linear(v))
        + sum(abs(bqm.get_quadratic(v, u)) for u, _ in bqm.iter_neighborhood(v))
        for v in bqm.variables
    )


def process_sa_response(response):
    """Extract the best sample (lowest energy) from SA response."""
    best_sample, best_energy = min(response.data(['sample', 'energy']), key=lambda rec: rec[1])
    S0 = [k for k, v in best_sample.items() if v == 0]
    S1 = [k for k, v in best_sample.items() if v == 1]
    return S0, S1, best_energy


def run_simulated_annealing_experiment(config):
    """Run simulated annealing experiments based on a configuration dict.

    Args:
        config (dict): Experiment parameters:
            baseline (bool): Use only EC_AUC if True; else use nDCG, recall, hit.
            metrics_paths (dict): Placeholder paths for each metric file.
            item_features_shape (int): Number of features.
            k_values (list[int]): Cardinality constraints.
            num_reads (int): Number of samples per run.
            num_runs_unconstrained (int): Runs without k-constraints.
            num_runs_constrained (int): Runs per k-value.
            save_path (str): CSV output placeholder.
            is_nn (bool): Select S1 if True, else S0.
    """
    # Load metric matrices
    metrics = {}
    if config['baseline']:
        raw = np.loadtxt(config['metrics_paths']['EC_AUC'], delimiter=',')
        mat = raw.copy()
        rows, cols = np.indices(mat.shape)
        mat[rows != cols] /= 2
        metrics['EC_AUC'] = mat
    else:
        metrics['nDCG']   = np.loadtxt(config['metrics_paths']['nDCG'])
        metrics['recall'] = np.loadtxt(config['metrics_paths']['recall'])
        metrics['hit']    = np.loadtxt(config['metrics_paths']['hit'])

    sampler = SimulatedAnnealingSampler()
    results = []
    features = list(range(config['item_features_shape']))

    for name, mat in metrics.items():
        bqm = mutual_information_bqm(features, mat)
        penalty = maximum_energy_delta(bqm)

        # Unconstrained sampling
        for run in range(1, config['num_runs_unconstrained'] + 1):
            resp = sampler.sample(bqm, num_reads=config['num_reads'])
            S0, S1, energy = process_sa_response(resp)
            selected = S1 if config['is_nn'] else S0
            results.append({
                'metric': name,
                'k': None,
                'run': run,
                'selected': selected,
                'energy': energy
            })

        # Constrained sampling
        for k in config.get('k_values', []):
            for run in range(1, config['num_runs_constrained'] + 1):
                kbqm = dimod.generators.combinations(bqm.variables, k, strength=penalty)
                kbqm.update(bqm)
                resp_k = sampler.sample(kbqm, num_reads=config['num_reads'])
                S0, S1, energy = process_sa_response(resp_k)
                selected = S1 if config['is_nn'] else S0
                results.append({
                    'metric': name,
                    'k': k,
                    'run': run,
                    'selected': selected,
                    'energy': energy
                })

    # Save results to CSV
    df = pd.DataFrame(results)
    out = Path(config['save_path'])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Results saved to {out}")


if __name__ == '__main__':
    example_config = {
        'baseline': True,
        'metrics_paths': {
            'EC_AUC': '<METRICS_DIR>/auc_differences.csv',
            'nDCG':    '<METRICS_DIR>/nDCG.txt',
            'recall':  '<METRICS_DIR>/recall.txt',
            'hit':     '<METRICS_DIR>/hit.txt'
        },
        'item_features_shape':     15,
        'k_values':               [12],
        'num_reads':              2000,
        'num_runs_unconstrained': 4,
        'num_runs_constrained':   4,
        'save_path':              '<OUTPUT_DIR>/sa_results.csv',
        'is_nn':                  False
    }
    run_simulated_annealing_experiment(example_config)
