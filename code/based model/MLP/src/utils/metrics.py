import pandas as pd
import torch
from sklearn.metrics import ndcg_score


def cal_nDCG(inter_True, all_preds, K):
    ndcg = ndcg_score(inter_True, all_preds, k = K)
    return ndcg

def calculate_recall_at_k(test_user_item_interactions_matrix, prediction_score, k):
    _, top_k_indices = torch.topk(prediction_score, k, dim=1)
    actual_interactions = test_user_item_interactions_matrix
    top_k_interactions = torch.gather(actual_interactions, 1, top_k_indices)
    true_positives_at_k = top_k_interactions.sum(dim=1)
    actual_positives = actual_interactions.sum(dim=1)
    actual_positives = torch.where(actual_positives == 0, torch.ones_like(actual_positives), actual_positives)
    recall_at_k_per_user = true_positives_at_k / actual_positives
    mean_recall_at_k = recall_at_k_per_user.mean().item()
    
    return mean_recall_at_k

def calculate_hit_at_k(user_item_interactions, prediction_score, k=10):
    # Get the top k predictions for each user
    _, top_k_indices = torch.topk(prediction_score, k, dim=1)
    top_k_interactions = torch.gather(user_item_interactions, 1, top_k_indices)
    hit_per_user = (top_k_interactions.sum(dim=1) > 0).float()
    hit_rate_at_k = hit_per_user.mean().item()
    
    return hit_rate_at_k