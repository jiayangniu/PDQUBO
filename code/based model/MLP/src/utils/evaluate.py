#!/usr/bin/env python3
"""
evaluate_utils.py

Evaluation functions for recommendation models, including nDCG masking.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from src.utils.utils import Cal_Cross_multi
from sklearn.metrics import accuracy_score, precision_score, recall_score
import numpy as np
import time


def evaluate_model(model, All_User, All_Item_feature, device):
    model.eval()
    all_preds = []

    # Move user and item feature tensors to the device
    All_User = All_User.to(device)
    All_Item_feature = All_Item_feature.to(device)

    with torch.no_grad():
        # Extract item IDs and feature vectors
        All_Item = All_Item_feature[:, 0].to(torch.int64)
        All_feature = All_Item_feature[:, 1:]
        # Compute item and user embeddings
        All_features_embed = model.Reasoning_get_item_embed(All_Item, All_feature)
        All_user_embed = model.Reasoning_get_user_embed(All_User)

    # Compute cross scores
    all_preds = Cal_Cross_multi(All_features_embed, All_user_embed)
    if torch.isnan(all_preds).any():
        print(All_features_embed)
        print(All_user_embed)
        raise ValueError("all_preds contains NaN values")
    return all_preds


def evaluate_model_CF(model, All_User, All_Item_feature, device):
    model.eval()
    all_preds = []

    # Move user and item feature tensors to the device
    All_User = All_User.to(device)
    All_Item_feature = All_Item_feature.to(device)

    with torch.no_grad():
        # Extract item IDs and compute embeddings without additional features
        All_Item = All_Item_feature[:, 0].to(torch.int64)
        All_features_embed = model.Reasoning_get_item_embed(All_Item)
        All_user_embed = model.Reasoning_get_user_embed(All_User)

    # Compute cross scores
    all_preds = Cal_Cross_multi(All_features_embed, All_user_embed)
    if torch.isnan(all_preds).any():
        print(All_features_embed)
        print(All_user_embed)
        raise ValueError("all_preds contains NaN values")
    return all_preds


def evaluate_ndcg(model, All_User, All_Item_feature, miss_feature_id, miss_feature_id_2):
    model.eval()

    # Clone the item-feature tensor and zero out two specified feature columns
    All_Item_feature_temp = All_Item_feature.clone()
    All_Item_feature_temp[:, miss_feature_id + 1] = 0
    All_Item_feature_temp[:, miss_feature_id_2 + 1] = 0

    # Prepare item IDs and feature vectors for embedding
    All_Item = All_Item_feature_temp[:, 0].to(torch.int64)
    All_feature = All_Item_feature_temp[:, 1:]

    with torch.no_grad():
        # Compute embeddings for items and users
        All_features_embed = model.Reasoning_get_item_embed(All_Item, All_feature)
        All_user_embed = model.Reasoning_get_user_embed(All_User)

        # Compute cross scores
        all_preds = Cal_Cross_multi(All_features_embed, All_user_embed)

        if torch.isnan(all_preds).any():
            print(All_features_embed)
            print(All_user_embed)
            raise ValueError("all_preds contains NaN values")

    return all_preds
