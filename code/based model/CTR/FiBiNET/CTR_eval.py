#!/usr/bin/env python3
"""
fibinet_individual_masking_evaluation.py

Load a sampled CTR dataset, train and evaluate a FiBiNET model,
and assess the impact of masking individual features by computing
LogLoss and AUC before and after masking and retraining.
Replace placeholder paths with actual directories or add CLI argument parsing.
"""

import os
import random
import ast
import numpy as np
import pandas as pd
import torch
import tensorflow as tf
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from deepctr_torch.inputs import SparseFeat, DenseFeat, get_feature_names
from deepctr_torch.models import FiBiNET

# 1. Fix all random seeds for reproducibility
def set_seed(seed=42):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

set_seed(42)

# Placeholder paths
data_path        = '<DATA_DIR>/sampled_data.csv'
model_save_path  = '<MODEL_DIR>/fibinet_model.pth'
feature_rank_csv = '<INPUT_DIR>/fiberank_selected_features.csv'
result_csv_path  = '<OUTPUT_DIR>/fibinet_masking_results.csv'

# 2. Read and preprocess data
data = pd.read_csv(data_path)
data['click'] = data['click'].astype(int)
data['hour']  = data['hour'].astype(str)
data['day']   = data['hour'].str[4:6].astype(int)
data['hour']  = data['hour'].str[6:8].astype(int)

# Define feature lists
sparse_features = [
    'C1', 'banner_pos', 'site_id', 'site_domain', 'site_category',
    'app_id', 'app_domain', 'app_category', 'device_id', 'device_ip',
    'device_model', 'device_type', 'device_conn_type'
] + [f'C{i}' for i in range(14, 22)]
dense_features = ['hour', 'day']
target = ['click']

# Fill missing values
data[sparse_features] = data[sparse_features].fillna('-1')
data[dense_features]  = data[dense_features].fillna(0)

# Encode sparse features
for feat in sparse_features:
    le = LabelEncoder()
    data[feat] = le.fit_transform(data[feat])

# Scale dense features to [0,1]
scaler = MinMaxScaler()
data[dense_features] = scaler.fit_transform(data[dense_features])

# Build feature columns for FiBiNET
fixlen_feature_columns = [
    SparseFeat(feat, data[feat].nunique()) for feat in sparse_features
] + [
    DenseFeat(feat, 1) for feat in dense_features
]
feature_names = get_feature_names(fixlen_feature_columns)

# Split into training and test sets
df_trainval, df_test = train_test_split(data, test_size=0.2, random_state=42)
df_train, df_val    = train_test_split(df_trainval, test_size=0.2, random_state=42)

train_input = {name: df_train[name] for name in feature_names}
val_input   = {name: df_val[name]   for name in feature_names}
test_input  = {name: df_test[name]  for name in feature_names}

y_train = df_train[target].values
y_val   = df_val[target].values
y_test  = df_test[target].values

# Initialize and train FiBiNET model
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
model = FiBiNET(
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
    train_input, y_train,
    validation_data=(val_input, y_val),
    batch_size=1024,
    epochs=1,
    verbose=2
)

# Save trained model
torch.save(model.state_dict(), model_save_path)
print(f"Model saved to {model_save_path}")

# Evaluate original performance
pred = model.predict(test_input, batch_size=len(df_test))
orig_logloss = log_loss(y_test, pred)
orig_auc     = roc_auc_score(y_test, pred)
print(f"Original Test LogLoss: {orig_logloss:.5f}, AUC: {orig_auc:.5f}")

# Load selected features ranking
rank_df = pd.read_csv(feature_rank_csv)
print(rank_df.head())

# List of all features
all_features = sparse_features + dense_features

# Function to mask features and evaluate

def evaluate_masking(model, mask_indices):
    """
    Mask specified feature indices in test input, evaluate
    LogLoss and AUC, retrain on unmasked features, and re-evaluate.
    """
    # Create a copy of test input and zero-out masked features
    masked_input = {k: v.copy() for k, v in test_input.items()}
    for idx in mask_indices:
        feat = all_features[idx]
        masked_input[feat] = np.zeros_like(masked_input[feat])

    # Evaluate masked performance
    pred_mask = model.predict(masked_input, batch_size=len(df_test))
    ll_mask = log_loss(y_test, pred_mask)
    auc_mask = roc_auc_score(y_test, pred_mask)

    # Retrain on unmasked features
    unmasked = [f for i, f in enumerate(all_features) if i not in mask_indices]
    sparse_um = [f for f in sparse_features if f in unmasked]
    dense_um  = [f for f in dense_features  if f in unmasked]
    fix_um = [SparseFeat(f, data[f].nunique()) for f in sparse_um] + [DenseFeat(f,1) for f in dense_um]
    names_um = get_feature_names(fix_um)
    train_um = {n: df_train[n] for n in names_um}
    test_um  = {n: df_test[n]  for n in names_um}

    model_um = FiBiNET(
        linear_feature_columns=fix_um,
        dnn_feature_columns=fix_um,
        task='binary',
        l2_reg_embedding=1e-5,
        device=device
    )
    model_um.compile('adagrad','binary_crossentropy',metrics=['binary_crossentropy','auc'])
    model_um.fit(train_um, y_train, batch_size=1024, epochs=1, verbose=2)

    pred_um = model_um.predict(test_um, batch_size=len(df_test))
    ll_um = log_loss(y_test, pred_um)
    auc_um = roc_auc_score(y_test, pred_um)
    return ll_mask, auc_mask, ll_um, auc_um

# Evaluate top few masks and record results
results = []
top_n = min(4, len(rank_df))
for i in range(top_n):
    mask_list = ast.literal_eval(rank_df.loc[i, 'Selected_features'])
    ll_m, auc_m, ll_rt, auc_rt = evaluate_masking(model, mask_list)
    print(f"Mask {mask_list}: LogLossΔ={ll_m-orig_logloss:.5f}, AUCΔ={orig_auc-auc_m:.5f}")
    results.extend([
        [mask_list, 'Masked LogLoss', ll_m],
        [mask_list, 'Masked AUC',    auc_m],
        [mask_list, 'Retrained LogLoss', ll_rt],
        [mask_list, 'Retrained AUC',     auc_rt]
    ])

# Save results to CSV
res_df = pd.DataFrame(results, columns=['Removed_Features','Metric','Value'])
res_df.to_csv(result_csv_path, index=False)
print(f"Results saved to {result_csv_path}")