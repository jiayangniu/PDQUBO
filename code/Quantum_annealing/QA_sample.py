"""
quantum_experiment.py

Run quantum annealing-based feature selection experiments using D-Wave QPU with EmbeddingComposite.
Paths in the example configuration are placeholders; replace with actual directories or integrate an argument parser.
"""

import itertools
from pathlib import Path

import dimod
import numpy as np
import pandas as pd
from dwave.system import DWaveSampler, EmbeddingComposite
from tqdm import tqdm


def mutual_information_bqm(features, metric_matrix):
    """Construct a BQM based on mutual information metric matrix."""
    bqm = dimod.BinaryQuadraticModel(dimod.BINARY)
    for i in features:
        bqm.add_variable(i, -metric_matrix[i, i])
    for i, j in itertools.permutations(features, 2):
        bqm.add_interaction(i, j, -metric_matrix[i, j])
    return bqm


def maximum_energy_delta(bqm):
    """Compute penalty strength: max(|linear| + sum |quadratic neighbors|)."""
    return max(
        abs(bqm.get_linear(v))
        + sum(abs(bqm.get_quadratic(v, u)) for u, _ in bqm.iter_neighborhood(v))
        for v in bqm.variables
    )


def process_all_samples(response, qubo_penalized, qubo_original):
    """Compute penalized and original energies for all samples."""
    results = []
    # assume sample keys are ints sorted
    for sample_dict, _ in response.data(['sample', 'energy']):
        vec = np.array([sample_dict[i] for i in sorted(sample_dict.keys())], dtype=int)
        e_pen = vec @ qubo_penalized @ vec
        e_orig = vec @ qubo_original @ vec
        results.append({
            'Sample': ''.join(map(str, vec.tolist())),
            'Energy_penalized': float(e_pen),
            'Energy_original': float(e_orig)
        })
    return results


def run_quantum_experiment(config):
    """Execute experiments for given config dict.

    config fields:
      - baseline (bool): True→use EC_AUC only, else use nDCG, recall, hit
      - metrics_paths (dict): file placeholders for each metric
      - item_features_shape (int)
      - k_values (list[int]) (optional)
      - num_reads (int)
      - save_path (str): CSV output placeholder
    """
    # Load metric matrices
    metrics = {}
    if config['baseline']:
        raw = np.loadtxt(config['metrics_paths']['EC_AUC'], delimiter=',')
        # halve off-diagonals for symmetric QUBO
        mat = raw.copy()
        i, j = np.indices(mat.shape)
        mat[i != j] /= 2
        metrics['EC_AUC'] = mat
    else:
        metrics['nDCG']  = np.loadtxt(config['metrics_paths']['nDCG'])
        metrics['recall']= np.loadtxt(config['metrics_paths']['recall'])
        metrics['hit']   = np.loadtxt(config['metrics_paths']['hit'])

    sampler = EmbeddingComposite(DWaveSampler())
    results = []
    features = list(range(config['item_features_shape']))

    for name, mat in metrics.items():
        bqm = mutual_information_bqm(features, mat)
        penalty = maximum_energy_delta(bqm)
        qubo_orig = bqm.to_numpy_matrix()
        # unconstrained sampling
        response = sampler.sample(bqm, num_reads=config['num_reads'])
        for rec in process_all_samples(response, qubo_orig, qubo_orig):
            rec.update({'metric': name, 'k_value': None})
            results.append(rec)
        # optional k-constraint sampling
        for k in config.get('k_values', []):
            kbqm = dimod.generators.combinations(bqm.variables, k, strength=penalty)
            kbqm.update(bqm)
            pen_mat = kbqm.to_numpy_matrix()
            resp_k = sampler.sample(kbqm, num_reads=config['num_reads'])
            for rec in process_all_samples(resp_k, pen_mat, qubo_orig):
                rec.update({'metric': name, 'k_value': k})
                results.append(rec)

    # Save
    df = pd.DataFrame(results)
    out = Path(config['save_path'])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Saved quantum results to {out}")


if __name__ == '__main__':
    example_config = {
        'baseline': True,
        'metrics_paths': {
            'EC_AUC': '<METRICS_DIR>/auc_differences.csv',
            'nDCG':    '<METRICS_DIR>/nDCG.txt',
            'recall':  '<METRICS_DIR>/recall.txt',
            'hit':     '<METRICS_DIR>/hit.txt'
        },
        'item_features_shape': 30,
        'k_values':           [],
        'num_reads':          2000,
        'save_path':          '<OUTPUT_DIR>/quantum_auc_results.csv'
    }
    run_quantum_experiment(example_config)