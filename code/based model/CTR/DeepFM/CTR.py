#!/usr/bin/env python3
"""
deepfm_feature_masking_evaluation.py

Load a sampled CTR dataset, train/evaluate a DeepFM model, then compute
LogLoss and AUC differences when masking each pair of features.
Replace the placeholder paths with actual directories or integrate CLI parsing.
"""

import pandas as pd
import numpy as np
import torch
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

from deepctr_torch.inputs import SparseFeat, DenseFeat, get_feature_names
from deepctr_torch.models import DeepFM

# Placeholder paths
DATA_PATH            = '<DATA_DIR>/sampled_data.csv'
MODEL_SAVE_PATH      = '<MODEL_DIR>/deepfm_model.pth'
LOGLOSS_DIFF_PATH    = '<OUTPUT_DIR>/logloss_differences.csv'
AUC_DIFF_PATH        = '<OUTPUT_DIR>/auc_differences.csv'

# 1. Read raw data
data = pd.read_csv(DATA_PATH)

# Ensure target column is integer
data['click'] = data['click'].astype(int)

# Extract day and hour from timestamp string
# Assume 'hour' column is in format YYYYMMDDhh as string
data['hour'] = data['hour'].astype(str)
data['day']  = data['hour'].str[4:6].astype(int)
data['hour'] = data['hour'].str[6:8].astype(int)

# 2. Define feature lists and subset
sparse_features = [
    'C1', 'banner_pos', 'site_id', 'site_domain', 'site_category',
    'app_id', 'app_domain', 'app_category', 'device_id', 'device_ip',
    'device_model', 'device_type', 'device_conn_type'
] + [f'C{i}' for i in range(14, 22)]
dense_features = ['hour', 'day']
# Specific subset to evaluate
feature_subset = [
    'C19', 'device_id', 'C17', 'C15', 'app_category', 'C21', 'day',
    'C1', 'device_conn_type', 'C16', 'C20', 'app_id', 'hour',
    'app_domain', 'device_model'
]
# Keep only features in the subset
sparse_features = [f for f in sparse_features if f in feature_subset]
dense_features  = [f for f in dense_features  if f in feature_subset]
target = ['click']

# 3. Fill missing values
data[sparse_features] = data[sparse_features].fillna('-1')
data[dense_features]  = data[dense_features].fillna(0)

# 4. Encode sparse features
for feat in sparse_features:
    encoder = LabelEncoder()
    data[feat] = encoder.fit_transform(data[feat])

# 5. Scale dense features to [0,1]
scaler = MinMaxScaler()
data[dense_features] = scaler.fit_transform(data[dense_features])

# 6. Build feature columns
fixlen_feature_columns = [
    SparseFeat(feat, data[feat].nunique()) for feat in sparse_features
] + [
    DenseFeat(feat, 1) for feat in dense_features
]
feature_names = get_feature_names(fixlen_feature_columns)

# 7. Split data into training and evaluation sets
train_val, test_eval = train_test_split(
    data, test_size=0.2, random_state=42
)
# Further split train_val into train and validation
train_df, val_df = train_test_split(
    train_val, test_size=0.2, random_state=42
)

train_model_input = {name: train_df[name] for name in feature_names}
val_model_input   = {name: val_df[name]   for name in feature_names}
test_model_input  = {name: test_eval[name] for name in feature_names}

# 8. Initialize and train DeepFM model
device = 'cpu'
if torch.cuda.is_available():
    device = 'cuda:0'
    print('Using GPU for training...')

model = DeepFM(
    linear_feature_columns=fixlen_feature_columns,
    dnn_feature_columns=fixlen_feature_columns,
    task='binary',
    l2_reg_embedding=1e-5,
    device=device
)
model.compile(
    optimizer='adagrad',
    loss='binary_crossentropy',
    metrics=['binary_crossentropy', 'auc']
)
model.fit(
    train_model_input,
    train_df[target].values,
    batch_size=1024,
    epochs=1,
    verbose=1,
    validation_data=(val_model_input, val_df[target].values)
)

# Save trained model weights
torch.save(model.state_dict(), MODEL_SAVE_PATH)
print(f"Model parameters saved to {MODEL_SAVE_PATH}")

# 9. Load the saved model for evaluation
model = DeepFM(
    linear_feature_columns=fixlen_feature_columns,
    dnn_feature_columns=fixlen_feature_columns,
    task='binary',
    l2_reg_embedding=1e-5,
    device=device
)
model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
model.eval()
print("Loaded model parameters for evaluation.")

# Evaluate on the test split
y_test = test_eval[target].values
pred_ans = model.predict(test_model_input, batch_size=len(test_eval))
original_logloss = log_loss(y_test, pred_ans)
original_auc     = roc_auc_score(y_test, pred_ans)
print(f"Original Test LogLoss: {original_logloss:.5f}")
print(f"Original Test AUC: {original_auc:.5f}")

# 10. Compute masked feature impact
all_features = sparse_features + dense_features
num_features = len(all_features)
logloss_diff = np.zeros((num_features, num_features))
auc_diff     = np.zeros((num_features, num_features))

for i in range(num_features):
    for j in range(i, num_features):
        # Copy and mask features
        masked_input = {k: v.copy() for k, v in test_model_input.items()}
        for idx in (i, j):
            feat = all_features[idx]
            masked_input[feat] = np.zeros_like(masked_input[feat])
        # Predict and compute metrics
        masked_pred = model.predict(masked_input, batch_size=len(test_eval))
        mloss = log_loss(y_test, masked_pred)
        mauc  = roc_auc_score(y_test, masked_pred)
        logloss_diff[i, j] = mloss - original_logloss
        auc_diff[i, j]     = original_auc - mauc
        if i != j:
            logloss_diff[j, i] = logloss_diff[i, j]
            auc_diff[j, i]     = auc_diff[i, j]
        print(f"Masked {all_features[i]}, {all_features[j]} -> LogLoss Δ={logloss_diff[i,j]:.5f}, AUC Δ={auc_diff[i,j]:.5f}")

# 11. Save the difference matrices
def save_matrix(mat, path, fmt='%.5f'):
    np.savetxt(path, mat, delimiter=',', fmt=fmt)

save_matrix(logloss_diff, LOGLOSS_DIFF_PATH)
save_matrix(auc_diff, AUC_DIFF_PATH)
print(f"Difference matrices saved to {LOGLOSS_DIFF_PATH} and {AUC_DIFF_PATH}")
