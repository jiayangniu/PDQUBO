#!/usr/bin/env python3
"""
knn_ndcg_evaluation.py

Compute nDCG for a simple item-based KNN recommender using cosine similarity.
Replace placeholder paths and parameters or integrate argument parsing as needed.
"""
import torch
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.metrics import ndcg_score
from pathlib import Path

# Configuration (replace placeholders or parse via argparse)
CONFIG = {
    'data_dir': '<DATA_DIR>',               # Directory containing URM and ICM files
    'urm_file': 'URM.csv',                  # User-Item interaction CSV
    'icm_file': '150_ICM.csv',              # Item-Feature matrix CSV
    'selected_range': [(0, 5000)],          # List of (start, end) tuples for ItemID selection
    'feature_selection': '<FEATURE_SELECTION_LIST>',  # e.g. list of FeatureID to keep
    'test_size': 0.2,
    'random_state': 20,
    'mask_features': (-1, -1),              # (feature1, feature2), -1 disables masking
    'top_k': 100,
    'ndcg_k': 10,
}
def load_and_filter(config):
    """Load URM and ICM, filter items by selected ranges."""
    data_dir = Path(config['data_dir'])
    urm = pd.read_csv(data_dir / config['urm_file'])
    icm = pd.read_csv(data_dir / config['icm_file'])

    # build selected IDs
    selected = []
    for start, end in config['selected_range']:
        selected.extend(range(start, end))

    urm = urm[urm['ItemID'].isin(selected)]
    icm = icm[icm['ItemID'].isin(selected)]
    return urm, icm


def remap_ids(urm, icm):
    """Map original UserID/ItemID to consecutive integers starting from 0."""
    item_ids = urm['ItemID'].unique()
    item_map = {orig: new for new, orig in enumerate(item_ids)}
    user_ids = urm['UserID'].unique()
    user_map = {orig: new for new, orig in enumerate(user_ids)}

    urm['UserID'] = urm['UserID'].map(user_map)
    urm['ItemID'] = urm['ItemID'].map(item_map)
    icm['ItemID'] = icm['ItemID'].map(item_map)
    return urm, icm, list(user_map.values()), list(item_map.values())


def build_interaction_matrices(urm, num_users, num_items, config):
    """Split URM into train/test matrices for evaluation."""
    train_df, test_df = train_test_split(
        urm, test_size=config['test_size'], random_state=config['random_state']
    )
    train_mat = torch.zeros((num_users, num_items), dtype=torch.float32)
    test_mat  = torch.zeros((num_users, num_items), dtype=torch.float32)

    # populate
    for df, mat in [(train_df, train_mat), (test_df, test_mat)]:
        rows = torch.tensor(df['UserID'].values)
        cols = torch.tensor(df['ItemID'].values)
        mat[rows, cols] = 1.0

    return train_mat, test_mat


def apply_mask(icm_tensor, mask_feats):
    """Zero out two feature columns if mask_feats indices are >=0."""
    f1, f2 = mask_feats
    if f1 >= 0 and f2 >= 0:
        icm_tensor[:, f1] = 0
        icm_tensor[:, f2] = 0
    return icm_tensor


def calculate_score(train_mat, sim_values, sim_indices):
    """Compute predicted scores for one user across all items."""
    # train_mat: [num_users x num_items]
    # sim_values: [num_items x top_k]
    # sim_indices: [num_items x top_k]
    scores = torch.zeros_like(train_mat)
    user_count, _ = train_mat.shape
    for u in range(user_count):
        user_row = train_mat[u].unsqueeze(0)  # [1 x num_items]
        # gather interactions
        mask = torch.gather(user_row.repeat(sim_indices.size(0),1), 1, sim_indices)
        weighted = mask * sim_values
        raw_scores = weighted.sum(dim=1)
        # zero out seen
        raw_scores = raw_scores * (1 - train_mat[u])
        denom = train_mat[u].sum().item() + 1e-6
        scores[u] = raw_scores / denom
    return scores


def calculate_ndcg(urm, icm, user_ids, item_ids, config):
    """Orchestrate dataset prep, similarity, scoring, and nDCG evaluation."""
    # pivot ICM
    icm_pivot = icm.pivot_table(
        index='ItemID', columns='FeatureID', values='Value'
    ).fillna(0)
    icm_pivot = icm_pivot[config['feature_selection']]
    icm_tensor = torch.tensor(icm_pivot.values)

    # mask features if needed
    icm_tensor = apply_mask(icm_tensor, config['mask_features'])

    # build interaction matrices
    num_users, num_items = len(user_ids), len(item_ids)
    train_mat, test_mat = build_interaction_matrices(urm, num_users, num_items, config)

    # compute item-item similarity
    sim = torch.tensor(cosine_similarity(icm_tensor.numpy()))
    sim = sim / (sim + 5.0)
    # top-k neighbors per item
    sim_idx = torch.argsort(sim, dim=1, descending=True)[:,1:config['top_k']+1]
    sim_val = torch.gather(sim, 1, sim_idx)

    # predict scores and evaluate nDCG
    pred = calculate_score(train_mat, sim_val, sim_idx)
    ndcg = ndcg_score(
        test_mat.numpy(), pred.numpy(), k=config['ndcg_k']
    )
    return ndcg

def main():
    # device check
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {dev}")

    urm, icm = load_and_filter(CONFIG)
    urm, icm, user_ids, item_ids = remap_ids(urm, icm)
    score = calculate_ndcg(urm, icm, user_ids, item_ids, CONFIG)
    print(f"nDCG@{CONFIG['ndcg_k']}: {score:.4f}")

if __name__ == '__main__':
    main()