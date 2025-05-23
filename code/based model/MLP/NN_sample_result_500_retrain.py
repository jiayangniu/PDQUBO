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

# Set a fixed random seed for reproducibility
set_seed(42)

batch_size = 1024 * 4
# Select GPU device if available, otherwise fall back to CPU
device = torch.device('cuda:2' if torch.cuda.is_available() else 'cpu')
current_script_dir = os.path.dirname(os.path.abspath(__file__))

# Load the processed dataset and item-feature table
dataset = pd.read_pickle(current_script_dir + '/data/processed/dataset_500.pkl')
dataset_item_feature = pd.read_pickle(current_script_dir + '/data/processed/dataset_item_feature_500.pkl')

# Remap ItemID and UserID to consecutive integers
dataset, dataset_item_feature = mapping_ItemID_UserID(dataset, dataset_item_feature)

# Build the full user and item-feature tensors for evaluation
All_User, All_Item_feature = vail_dataset(dataset, dataset_item_feature)

# Merge features into the interaction dataset
dataset = connect_feature(dataset, dataset_item_feature)

user_num = len(dataset['UserID'].unique())
item_num = len(dataset['PositiveItemID'].unique())

# Split into training and test sets
train_data, test_data = train_test_split(dataset, test_size=0.2, random_state=20)

# Build the test interaction matrix
test_user_item_interactions_matrix = np.zeros((user_num, item_num))
test_user_item_interactions_matrix[test_data['UserID'], test_data['PositiveItemID']] = 1

# Build the training interaction matrix and mask
train_user_item_interactions_matrix = np.zeros((user_num, item_num))
train_user_item_interactions_matrix[train_data['UserID'], train_data['PositiveItemID']] = 1
mask = train_user_item_interactions_matrix == 1

# Prepare PyTorch datasets and loaders
train_dataset = CustomDataset(train_data)
test_dataset = CustomDataset(test_data)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False)

print(f"Train Dataset Length: {len(train_dataset)}")
print(f"Test Dataset Length: {len(test_dataset)}")

# Model hyperparameters
embed_dim      = 64    # Embedding dimension for users/items
feature_dim    = 500   # Number of item features
hidden_dims    = []    # Hidden layer sizes (empty = no hidden layers)
num_epochs     = 10
learning_rate  = 0.07
k              = 10    # Top-k for evaluation
miss_feature_id = 500  # Feature index to mask (out of range disables masking)

# Initialize the recommender and load pretrained weights
model = RecommenderSystem(user_num, item_num, embed_dim, feature_dim, hidden_dims)
model_path = '/home/sh0/S4068570/WWW25a/NN-based-modal/saved_models/best_500_mlp_model_epoch_0.1401.pth'
state_dict = torch.load(model_path, map_location=device, weights_only=True)  # Load only weights
model.load_state_dict(state_dict)
model = model.to(device)

# Move test interactions and mask to the same device
test_user_item_interactions_matrix = torch.tensor(test_user_item_interactions_matrix).to(device)
mask = torch.tensor(mask).to(device)

# Compute baseline metrics: nDCG, Recall@k, Hit@k
all_preds = evaluate_model(model, All_User, All_Item_feature, device)  # Predictions on GPU
all_preds[mask] = 0  # Zero out already-seen interactions

nDCG        = cal_nDCG(test_user_item_interactions_matrix.cpu().numpy(),
                       all_preds.cpu().numpy(), k)
recall_at_k = calculate_recall_at_k(test_user_item_interactions_matrix, all_preds, k)
hit_at_k    = calculate_hit_at_k(test_user_item_interactions_matrix, all_preds, k)

# Print baseline results
print(f'Base nDCG: {nDCG:.4f}, Recall@{k}: {recall_at_k:.4f}, Hit@{k}: {hit_at_k:.4f}')

# Move item-feature tensor back to CPU for masking evaluations
All_Item_feature = All_Item_feature.cpu()

# Load sampling results from SGD runs and the baseline file
csv_file_path_0 = '/home/sh0/S4068570/WWW25a/QC/sample_results/SGD/500/baseline_sampling_results_NN_500.csv'
csv_file_path   = '/home/sh0/S4068570/WWW25a/QC/sample_results/SGD/500/NN_sampling_results_500.csv'
df0 = pd.read_csv(csv_file_path_0)
df  = pd.read_csv(csv_file_path)
combined_df = pd.concat([df, df0], ignore_index=True)

results = []
# For each sampling run, mask the selected features and re-evaluate
for _, row in combined_df.iterrows():
    # Parse the list of selected feature indices
    selected_features = ast.literal_eval(row['Selected_features'])
    # Adjust indices by +1 to skip the ItemID column
    adjusted_indices = [i + 1 for i in selected_features]

    # Create a copy of the item-feature tensor and zero out masked columns
    All_Item_feature_copy = copy.deepcopy(All_Item_feature)
    All_Item_feature_copy[:, adjusted_indices] = 0

    # Evaluate the model with these features masked
    all_preds = evaluate_model(model, All_User, All_Item_feature_copy.to(device), device)
    all_preds[mask] = 0  # Apply interaction mask

    # Compute metrics
    nDCG_masked  = cal_nDCG(test_user_item_interactions_matrix.cpu().numpy(),
                             all_preds.cpu().numpy(), k)
    recall_masked = calculate_recall_at_k(test_user_item_interactions_matrix, all_preds, k)
    hit_masked    = calculate_hit_at_k(test_user_item_interactions_matrix, all_preds, k)

    results.append({
        'metric':    row['metric'],
        'k_value':   row['k_value'],
        'run_number': row['run_number'],
        'nDCG':      nDCG_masked,
        'hit':       hit_masked,
        'recall':    recall_masked
    })

# Save detailed metrics to CSV
result_df = pd.DataFrame(results)
output_path = '/home/sh0/S4068570/WWW25a/QC/sample_metrics_result/SGD/500/NN_metrics_results.csv'
result_df.to_csv(output_path, index=False)

print("All metrics computed and saved to file.")