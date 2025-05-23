#!/usr/bin/env python3
"""
fibinet_pairwise_masking_evaluation.py

Load a sampled CTR dataset, train and evaluate a FiBiNET model on a selected feature subset,
then compute pairwise feature masking impact on LogLoss and AUC.
Replace placeholder paths with actual directories or integrate CLI arguments.
"""

import pandas as pd
import numpy as np
import torch
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from deepctr_torch.inputs import SparseFeat, DenseFeat, get_feature_names
from deepctr_torch.models import FiBiNET
from tqdm import tqdm

# Placeholder paths
data_path       = '<DATA_DIR>/sampled_data.csv'
model_save_path = '<MODEL_DIR>/fibinet_model.pth'
output_ll_path  = '<OUTPUT_DIR>/logloss_differences.csv'
output_auc_path = '<OUTPUT_DIR>/auc_differences.csv'

# 1. Read raw data
data = pd.read_csv(data_path)

data['click'] = data['click'].astype(int)
# Extract day and hour from timestamp string
# Assume 'hour' column format: YYYYMMDDhh
data['hour'] = data['hour'].astype(str)
data['day']  = data['hour'].str[4:6].astype(int)
data['hour'] = data['hour'].str[6:8].astype(int)

# 2. Define feature subset
all_sparse = [
    'C1', 'banner_pos', 'site_id', 'site_domain', 'site_category',
    'app_id', 'app_domain', 'app_category', 'device_id', 'device_ip',
    'device_model', 'device_type', 'device_conn_type'
] + [f'C{i}' for i in range(14, 22)]
all_dense = ['hour', 'day']
# Specific subset to evaluate
feature_subset = [
    'C16', 'device_type', 'C18', 'device_id', 'device_ip',
    'C21', 'site_category', 'device_conn_type', 'C17',
    'banner_pos', 'app_domain', 'day', 'C20'
]
# Filter features by subset
dense_features  = [f for f in all_dense  if f in feature_subset]
sparse_features = [f for f in all_sparse if f in feature_subset]
target = ['click']

# 3. Handle missing values
data[sparse_features] = data[sparse_features].fillna('-1')
data[dense_features]  = data[dense_features].fillna(0)

# 4. Encode sparse categorical features
for feat in sparse_features:
    le = LabelEncoder()
    data[feat] = le.fit_transform(data[feat])

# 5. Scale dense features to [0,1]
scaler = MinMaxScaler()
data[dense_features] = scaler.fit_transform(data[dense_features])

# 6. Build feature columns for FiBiNET
fixlen_feats = [
    SparseFeat(feat, data[feat].nunique()) for feat in sparse_features
] + [
    DenseFeat(feat, 1) for feat in dense_features
]
feature_names = get_feature_names(fixlen_feats)

# 7. Split into train and test sets
df_trainval, df_test = train_test_split(data, test_size=0.2, random_state=42)
df_train, df_val    = train_test_split(df_trainval, test_size=0.2, random_state=42)

train_input = {n: df_train[n] for n in feature_names}
val_input   = {n: df_val[n]   for n in feature_names}
test_input  = {n: df_test[n]  for n in feature_names}

y_train = df_train[target].values
y_test  = df_test[target].values

# 8. Initialize and train FiBiNET model
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
model = FiBiNET(
    linear_feature_columns=fixlen_feats,
    dnn_feature_columns=fixlen_feats,
    task='binary',
    l2_reg_embedding=1e-5,
    device=device
)
model.compile(
    optimizer='adagrad',
    loss='binary_crossentropy',
    metrics=['binary_crossentropy','auc']
)
model.fit(
    train_input, y_train,
    validation_data=(val_input, df_val[target].values),
    batch_size=1024,
    epochs=1,
    verbose=2
)
# Save model weights
torch.save(model.state_dict(), model_save_path)
print(f"Model saved to {model_save_path}")

# Evaluate original performance
pred_orig = model.predict(test_input, batch_size=len(df_test))
orig_ll   = log_loss(y_test, pred_orig)
orig_auc  = roc_auc_score(y_test, pred_orig)
print(f"Original Test LogLoss: {orig_ll:.5f}, AUC: {orig_auc:.5f}")

# 9. Compute pairwise feature masking impact
all_features = sparse_features + dense_features
n = len(all_features)
logloss_diff = np.zeros((n,n))
auc_diff     = np.zeros((n,n))

for i in range(n):
    for j in range(i, n):
        # Copy and mask features in test input
        masked = {k: v.copy() for k,v in test_input.items()}
        for idx in (i, j):
            feat = all_features[idx]
            masked[feat] = np.zeros_like(masked[feat])
        # Predict with masked features
        pred_m = model.predict(masked, batch_size=len(df_test))
        ll_m   = log_loss(y_test, pred_m)
        auc_m  = roc_auc_score(y_test, pred_m)
        # Record differences
        logloss_diff[i,j] = ll_m - orig_ll
        auc_diff[i,j]     = orig_auc - auc_m
        if i != j:
            logloss_diff[j,i] = logloss_diff[i,j]
            auc_diff[j,i]     = auc_diff[i,j]
        print(f"Masked {all_features[i]}, {all_features[j]} -> ΔLogLoss={logloss_diff[i,j]:.5f}, ΔAUC={auc_diff[i,j]:.5f}")

# 10. Save difference matrices
np.savetxt(output_ll_path, logloss_diff, delimiter=',', fmt='%.5f')
np.savetxt(output_auc_path, auc_diff, delimiter=',', fmt='%.5f')
print(f"Saved LogLoss diffs to {output_ll_path} and AUC diffs to {output_auc_path}")
