#!/usr/bin/env python3
"""
knn_ndcg_evaluation.py

Compute nDCG for item-based KNN recommendations (supports different ICM sizes).
Replace placeholder paths and parameters or integrate CLI/argparse as needed.
"""

import torch
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.metrics import ndcg_score
from pathlib import Path

# Config: replace placeholders or parse arguments
CONFIG = {
    'data_dir': '<DATA_DIR>',            # Directory with URM and ICM files
    'urm_file': 'URM.csv',               # Interaction file
    'icm_file': '500_ICM.csv',           # ICM file (e.g., '150_ICM.csv' or '500_ICM.csv')
    'selected_ranges': [(0, 6000), (17000, 18000)],
    'feature_selection': list(range(500)),  # list of FeatureIDs to include
    'mask_features': (-1, -1),           # pair of feature indices to mask; use (-1,-1) to skip
    'test_size': 0.2,
    'random_state': 20,
    'top_k': 100,
    'ndcg_k': 10,
}


def load_and_filter(config):
    """Load URM and ICM, and filter by ItemID ranges."""
    base = Path(config['data_dir'])
    urm = pd.read_csv(base / config['urm_file'])
    icm = pd.read_csv(base / config['icm_file'])

    # build selected ID list
    selected = []
    for start, end in config['selected_ranges']:
        selected += list(range(start, end))

    urm = urm[urm['ItemID'].isin(selected)]
    icm = icm[icm['ItemID'].isin(selected)]
    return urm, icm


def remap_ids(urm, icm):
    """Remap UserID and ItemID to 0-based indices across URM and ICM."""
    item_ids = urm['ItemID'].unique()
    user_ids = urm['UserID'].unique()

    item_map = {orig: new for new, orig in enumerate(item_ids)}
    user_map = {orig: new for new, orig in enumerate(user_ids)}

    urm['UserID'] = urm['UserID'].map(user_map)
    urm['ItemID'] = urm['ItemID'].map(item_map)
    icm['ItemID'] = icm['ItemID'].map(item_map)

    return urm, icm, len(user_ids), len(item_ids)


def build_matrices(urm, num_users, num_items, config):
    """Split URM into train/test torch matrices."""
    train_df, test_df = train_test_split(
        urm, test_size=config['test_size'], random_state=config['random_state']
    )
    train_mat = torch.zeros((num_users, num_items), dtype=torch.float32)
    test_mat  = torch.zeros_like(train_mat)

    train_mat[torch.tensor(train_df['UserID'].values),
              torch.tensor(train_df['ItemID'].values)] = 1.0
    test_mat [torch.tensor(test_df['UserID'].values),
              torch.tensor(test_df['ItemID'].values)] = 1.0

    return train_mat, test_mat


def apply_mask(icm_tensor, mask_feats):
    """Zero out specified feature columns in ICM tensor."""
    f1, f2 = mask_feats
    if f1 >= 0 and f2 >= 0:
        icm_tensor[:, f1] = 0
        icm_tensor[:, f2] = 0
    return icm_tensor


def calculate_score(train_mat, sim_vals, sim_idx):
    """Compute predicted scores for all users."""
    users, items = train_mat.shape
    scores = torch.zeros_like(train_mat)
    for u in range(users):
        user_vec = train_mat[u].unsqueeze(0)  # [1 x items]
        interactions = user_vec.repeat(items, 1)
        masked = torch.gather(interactions, 1, sim_idx)
        weighted = masked * sim_vals
        raw = weighted.sum(dim=1)
        raw = raw * (1 - train_mat[u])
        denom = train_mat[u].sum().item() + 1e-6
        scores[u] = raw / denom
    return scores


def calculate_ndcg(config):
    """Full pipeline: data load, preprocess, similarity, scoring, nDCG evaluation."""
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    urm, icm = load_and_filter(config)
    urm, icm, num_users, num_items = remap_ids(urm, icm)

    # Pivot ICM and select features
    icm_pivot = icm.pivot_table(
        index='ItemID', columns='FeatureID', values='Value'
    ).fillna(0)[config['feature_selection']]
    icm_tensor = torch.tensor(icm_pivot.values, dtype=torch.float32, device=device)

    icm_tensor = apply_mask(icm_tensor, config['mask_features'])

    train_mat, test_mat = build_matrices(urm, num_users, num_items, config)

    # Item-item similarity
    sim = torch.tensor(cosine_similarity(icm_tensor.cpu().numpy()), device=device)
    sim = sim / (sim + 5.0)
    idx = torch.argsort(sim, dim=1, descending=True)[:, 1:config['top_k'] + 1]
    vals = torch.gather(sim, 1, idx)

    # Prediction and nDCG
    preds = calculate_score(train_mat, vals, idx)
    ndcg = ndcg_score(test_mat.cpu().numpy(), preds.cpu().numpy(), k=config['ndcg_k'])
    return ndcg


def main():
    score = calculate_ndcg(CONFIG)
    print(f"nDCG@{CONFIG['ndcg_k']}: {score:.4f}")

if __name__ == '__main__':
    main()
