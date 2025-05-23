"""
evaluate_and_aggregate_metrics.py

Load a trained model, compute base recommendation metrics, then evaluate
masked feature selections on sampling results, and aggregate metrics.
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from data.datasets import CustomDataset
from src.utils.utils import connect_feature, mapping_ItemID_UserID, vail_dataset, set_seed
from src.models.model import RecommenderSystem
from src.training.train import train_model
from src.utils.evaluate import evaluate_model, evaluate_ndcg
from src.utils.metrics import cal_nDCG, calculate_recall_at_k, calculate_hit_at_k
from tqdm import tqdm
import os
import ast
import copy

# Set random seed for reproducibility
set_seed(42)

batch_size = 1024 * 4
# Select GPU device if available
device = torch.device('cuda:2' if torch.cuda.is_available() else 'cpu')
current_script_dir = os.path.dirname(os.path.abspath(__file__))

# Load processed datasets
dataset = pd.read_pickle(current_script_dir + '/data/processed/dataset_500.pkl')
dataset_item_feature = pd.read_pickle(current_script_dir + '/data/processed/dataset_item_feature_500.pkl')

# Remap item and user IDs in both dataframes
dataset, dataset_item_feature = mapping_ItemID_UserID(dataset, dataset_item_feature)
# Create full user and item feature tensors for evaluation
All_User, All_Item_feature = vail_dataset(dataset, dataset_item_feature)
# Merge features into training DataFrame
dataset = connect_feature(dataset, dataset_item_feature)

user_num = len(dataset['UserID'].unique())
item_num = len(dataset['PositiveItemID'].unique())

# Split dataset into training and testing sets
train_data, test_data = train_test_split(dataset, test_size=0.2, random_state=20)

# Build test interaction matrix
test_user_item_interactions_matrix = np.zeros((user_num, item_num))
test_user_item_interactions_matrix[test_data['UserID'], test_data['PositiveItemID']] = 1

# Build train interaction matrix and mask
train_user_item_interactions_matrix = np.zeros((user_num, item_num))
train_user_item_interactions_matrix[train_data['UserID'], train_data['PositiveItemID']] = 1
mask = train_user_item_interactions_matrix == 1

# Construct PyTorch datasets and loaders
train_dataset = CustomDataset(train_data)
test_dataset = CustomDataset(test_data)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

print(f"Train Dataset Length: {len(train_dataset)}")
print(f"Test Dataset Length: {len(test_dataset)}")

# Model and training parameters
embed_dim = 64
feature_dim = 500
hidden_dims = []
num_epochs = 10
learning_rate = 0.07
k = 10
miss_feature_id = 500

# Initialize model and load pretrained weights
model = RecommenderSystem(user_num, item_num, embed_dim, feature_dim, hidden_dims)
model_path = '/home/sh0/S4068570/WWW25a/NN-based-modal/saved_models/best_500_mlp_model_epoch_0.1401.pth'
state_dict = torch.load(model_path, map_location=device, weights_only=True)  # load only weights
model.load_state_dict(state_dict)  # apply weights to model
model = model.to(device)

# Move test matrix and mask to GPU
test_user_item_interactions_matrix = torch.tensor(test_user_item_interactions_matrix).to(device)
mask = torch.tensor(mask).to(device)

# Compute baseline nDCG, recall@k, and hit@k
all_preds = evaluate_model(model, All_User, All_Item_feature, device)
all_preds[mask] = 0  # apply mask on GPU
nDCG = cal_nDCG(test_user_item_interactions_matrix.cpu().numpy(), all_preds.cpu().numpy(), k)
recall_at_k = calculate_recall_at_k(test_user_item_interactions_matrix, all_preds, k)
hit_at_k = calculate_hit_at_k(test_user_item_interactions_matrix, all_preds, k)

# Baseline metrics
base_nDCG = nDCG
base_recall = recall_at_k
base_hit = hit_at_k
print(f'Base nDCG: {base_nDCG:.4f}, Recall@{k}: {base_recall:.4f}, Hit@{k}: {base_hit:.4f}')

# Read sampling results and evaluate masked features
All_Item_feature = All_Item_feature.cpu()
csv_file_path = '/home/sh0/S4068570/WWW25a/QC/sample_results/Hybrid/500/sampling_results_NN.csv'
df = pd.read_csv(csv_file_path)
result = []
for index, row in df.iterrows():
    selected_features = ast.literal_eval(row['Selected_features'])  # parse list
    adjusted_indices = [i + 1 for i in selected_features]

    # Mask selected features by zeroing them
    All_Item_feature_copy = copy.deepcopy(All_Item_feature)
    All_Item_feature_copy[:, adjusted_indices] = 0
    
    # Evaluate model with masked features
    all_preds = evaluate_model(model, All_User, All_Item_feature_copy, device)
    all_preds[mask] = 0  # apply mask
    
    # Compute metrics
    nDCG = cal_nDCG(test_user_item_interactions_matrix.cpu().numpy(), all_preds.cpu().numpy(), k)
    recall = calculate_recall_at_k(test_user_item_interactions_matrix, all_preds, k)
    hit = calculate_hit_at_k(test_user_item_interactions_matrix, all_preds, k)
    
    result.append({
        'metric': row['metric'],
        'k_value': row['k_value'],
        'run_number': row['run_number'],
        'nDCG': nDCG,
        'hit': hit,
        'recall': recall
    })

# Save detailed metrics to CSV
result_df = pd.DataFrame(result)
output_path = '/home/sh0/S4068570/WWW25a/QC/sample_metrics_result/Hybrid/500/sampling_results_NN.csv'
result_df.to_csv(output_path, index=False)

print("All metrics calculation complete, results saved to file.")

# Aggregate metrics by metric and k_value
csv_path = output_path
agg_df = pd.read_csv(csv_path)
avg_metrics = agg_df.groupby(['metric', 'k_value'], as_index=False).agg({
    'nDCG': 'mean',
    'hit': 'mean',
    'recall': 'mean'
})
# Save aggregated metrics to CSV
output_path2 = '/home/sh0/S4068570/WWW25a/QC/group_metrics/Hybrid/500/sampling_results_NN.csv'
avg_metrics.to_csv(output_path2, index=False, columns=['metric', 'k_value', 'nDCG', 'hit', 'recall'])
