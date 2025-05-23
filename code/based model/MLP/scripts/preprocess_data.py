#!/usr/bin/env python3
"""
data_negative_sampling.py

Preprocess URM and ICM, perform ID remapping, construct item features,
and generate labeled positive/negative samples via negative sampling.
Replace placeholder paths or integrate CLI parsing as needed.
"""

import os
from pathlib import Path
import pandas as pd
import numpy as np

def load_raw_data(raw_dir):
    """Load URM and ICM CSVs from raw data directory."""
    urm_path = Path(raw_dir) / 'URM.csv'
    icm_path = Path(raw_dir) / '500_ICM.csv'
    urm = pd.read_csv(urm_path)
    icm = pd.read_csv(icm_path)
    return urm, icm


def filter_items(urm, icm, selected_ranges):
    """Filter URM and ICM by ItemID ranges."""
    selected = []
    for start, end in selected_ranges:
        selected.extend(range(start, end))
    urm = urm[urm['ItemID'].isin(selected)].copy()
    icm = icm[icm['ItemID'].isin(selected)].copy()
    return urm, icm


def remap_ids(urm, icm):
    """Remap UserID and ItemID to consecutive integers starting from 0."""
    unique_items = urm['ItemID'].unique()
    item_map = {orig: new for new, orig in enumerate(unique_items)}
    unique_users = urm['UserID'].unique()
    user_map = {orig: new for new, orig in enumerate(unique_users)}
    urm['UserID'] = urm['UserID'].map(user_map)
    urm['ItemID'] = urm['ItemID'].map(item_map)
    icm['ItemID'] = icm['ItemID'].map(item_map)
    return urm, icm


def build_item_feature_table(icm, max_feature_id):
    """Construct dense item-feature matrix (DataFrame) with all features."""
    # pivot to wide format
    table = icm.pivot_table(
        index='ItemID', columns='FeatureID', values='Value', fill_value=0
    )
    # add missing feature columns
    all_feats = set(range(max_feature_id + 1))
    missing = all_feats - set(table.columns)
    for f in missing:
        table[f] = 0
    table = table.reindex(sorted(table.columns), axis=1)
    table.reset_index(inplace=True)
    return table


def negative_sampling(urm, all_item_ids, negative_ratio=1):
    """Generate negative samples for each positive interaction at given ratio."""
    samples = []
    for user in urm['UserID'].unique():
        pos_items = urm.loc[urm['UserID']==user, 'ItemID'].values
        neg_pool = np.setdiff1d(all_item_ids, pos_items)
        for pos in pos_items:
            negs = np.random.choice(neg_pool, size=negative_ratio, replace=True)
            for neg in negs:
                samples.append((user, pos, neg))
    return pd.DataFrame(samples, columns=['UserID','PositiveItemID','NegativeItemID'])


def merge_and_label(neg_df, item_feat_table):
    """Explode negatives, combine with positives, merge features, and label samples."""
    # positives
    pos_df = neg_df[['UserID','PositiveItemID']].copy()
    pos_df.rename(columns={'PositiveItemID':'ItemID'}, inplace=True)
    pos_df['Label'] = 1
    # negatives
    neg_df = neg_df.rename(columns={'NegativeItemID':'ItemID'})
    neg_df = neg_df[['UserID','ItemID']].copy()
    neg_df['Label'] = 0
    # combine
    combined = pd.concat([pos_df, neg_df], ignore_index=True)
    # merge item features
    merged = combined.merge(item_feat_table, on='ItemID', how='left')
    return merged


def main():
    # Configuration
    RAW_DIR = '<RAW_DATA_DIR>'
    PROCESSED_DIR = '<PROCESSED_DATA_DIR>'
    SELECTED_RANGES = [(0,18022)]  # adjust as needed
    NEG_RATIO = 9

    # Load and filter
    urm, icm = load_raw_data(RAW_DIR)
    urm, icm = filter_items(urm, icm, SELECTED_RANGES)
    urm, icm = remap_ids(urm, icm)

    # Build item-feature table
    max_f = icm['FeatureID'].max()
    item_feat_table = build_item_feature_table(icm, max_f)

    # Negative sampling
    all_items = item_feat_table['ItemID'].unique()
    neg_df = negative_sampling(urm, all_items, NEG_RATIO)

    # Merge and label
    final_df = merge_and_label(neg_df, item_feat_table)

    # Save
    out_dir = Path(PROCESSED_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / 'combined_samples_500.csv'
    final_df.to_csv(out_path, index=False)
    print(f"Saved combined samples to {out_path}")

if __name__ == '__main__':
    main()