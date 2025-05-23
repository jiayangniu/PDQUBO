"""
hybrid_experiment.py

Run hybrid quantum-classical feature selection experiments using D-Wave LeapHybridSampler.
Paths in the example configuration are placeholders. Replace them with actual directories or integrate an argument parser.
"""

import itertools
from pathlib import Path

import dimod
import numpy as np
import pandas as pd
from dwave.system import LeapHybridSampler
from tqdm import tqdm


def mutual_information_bqm(features, metric_matrix):
    """Construct a Binary Quadratic Model (BQM) based on mutual information.

    Args:
        features (list[int]): List of feature indices.
        metric_matrix (np.ndarray): Square matrix of pairwise metrics.

    Returns:
        dimod.BinaryQuadraticModel: BQM with linear and quadratic biases.
    """
    bqm = dimod.BinaryQuadraticModel(dimod.BINARY)
    # Add linear biases (negative diagonal entries)
    for label in features:
        bqm.add_variable(label, -metric_matrix[label, label])
    # Add quadratic biases (negative off-diagonal entries)
    for i, j in itertools.permutations(features, 2):
        bqm.add_interaction(i, j, -metric_matrix[i, j])
    return bqm


def maximum_energy_delta(bqm):
    """Compute the maximum energy delta for penalty strength.

    Returns:
        float: Maximum of |linear| + sum of |quadratic neighbors| for all variables.
    """
    return max(
        abs(bqm.get_linear(v))
        + sum(abs(bqm.get_quadratic(v, u)) for u, _ in bqm.iter_neighborhood(v))
        for v in bqm.variables
    )


def process_quantum_response(response):
    """Extract best sample (lowest energy) from a sampler response.

    Args:
        response (dimod.Response): Sampler response object.

    Returns:
        tuple(list[int], list[int], float): Indices set to 0, indices set to 1, and best energy.
    """
    best_record = min(response.data(['sample', 'energy']), key=lambda rec: rec[1])
    sample_dict, energy = best_record
    S0 = [k for k, v in sample_dict.items() if v == 0]
    S1 = [k for k, v in sample_dict.items() if v == 1]
    return S0, S1, energy


def run_hybrid_experiment(config):
    """Run hybrid experiments based on a configuration dictionary.

    Args:
        config (dict): Experiment parameters:
            baseline (bool): If True, use only EC_AUC; else use nDCG, recall, hit.
            metrics_paths (dict): Mapping metric names to file paths (placeholders).
            item_features_shape (int): Number of features in the dataset.
            k_values (list[int]): Cardinality constraint values.
            save_path (str): Path to save the CSV results (placeholder).
            is_nn (bool): Flag to choose feature set S1 (True) or S0 (False).
    """
    # Load metrics from files
    metrics = {}
    if config['baseline']:
        metrics['EC_AUC'] = np.loadtxt(config['metrics_paths']['EC_AUC'], delimiter=',')
    else:
        metrics['nDCG']   = np.loadtxt(config['metrics_paths']['nDCG'])
        metrics['recall'] = np.loadtxt(config['metrics_paths']['recall'])
        metrics['hit']    = np.loadtxt(config['metrics_paths']['hit'])

    sampler = LeapHybridSampler()
    results = []
    features = list(range(config['item_features_shape']))

    for name, matrix in metrics.items():
        bqm     = mutual_information_bqm(features, matrix)
        penalty = maximum_energy_delta(bqm)

        # Unconstrained sampling runs
        for run in range(1, 6):
            response = sampler.sample(bqm)
            S0, S1, energy = process_quantum_response(response)
            selected = S1 if config['is_nn'] else S0
            results.append({
                'metric':  name,
                'k':       None,
                'run':     run,
                'selected': selected,
                'energy':  energy
            })

        # Constrained sampling for each k value
        for k in tqdm(config['k_values'], desc=f'Sampling {name}'):
            for run in range(1, 6):
                kbqm = dimod.generators.combinations(bqm.variables, k, strength=penalty)
                kbqm.update(bqm)
                response = sampler.sample(kbqm)
                S0, S1, energy = process_quantum_response(response)
                selected = S1 if config['is_nn'] else S0
                results.append({
                    'metric':  name,
                    'k':       k,
                    'run':     run,
                    'selected': selected,
                    'energy':  energy
                })

    # Save results to CSV
    df = pd.DataFrame(results)
    out_path = Path(config['save_path'])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Results saved to {out_path}")


if __name__ == '__main__':
    # Example configuration (replace placeholders):
    example_config = {
        'baseline': True,
        'metrics_paths': {
            'EC_AUC':  '<METRICS_DIR>/auc_differences.csv',
            'nDCG':    '<METRICS_DIR>/nDCG_values.csv',
            'recall':  '<METRICS_DIR>/recall_values.csv',
            'hit':     '<METRICS_DIR>/hit_values.csv'
        },
        'item_features_shape': 39,
        'k_values':           [33, 34, 35, 36, 37, 38],
        'save_path':          '<OUTPUT_DIR>/DeepFM_auc_differences_results.csv',
        'is_nn':              True
    }
    run_hybrid_experiment(example_config)