#!/usr/bin/env python3
"""
deepfm_individual_masking_evaluation.py

Load a sampled click-through-rate dataset, train and evaluate a DeepFM model,
then assess the impact of masking individual features by computing
LogLoss and AUC before and after masking, and retraining on unmasked features.
Replace placeholder paths with actual directories or integrate CLI arguments.
"""

import os
import random
import ast
import copy

import pandas as pd
import numpy as np
import torch
import tensorflow as tf
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from deepctr_torch.inputs import SparseFeat, DenseFeat, get_feature_names
from deepctr_torch.models import DeepFM

# Function to fix all random seeds for reproducibility
def set_seed(seed=42):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

# Apply the seed
set_seed(42)

# Placeholder paths
DATA_PATH       = '<DATA_DIR>/sampled_data.csv'
MODEL_PATH      = '<MODEL_DIR>/deepfm_model.pth'
RESULT_PATH     = '<OUTPUT_DIR>/deepfm_individual_masking_results.csv'
FEATURE_RANK_CSV= '<OUTPUT_DIR>/feature_rank.csv'

# 1. Read the raw sampled dataset
data = pd.read_csv(DATA_PATH)
print(data.head())

# 2. Prepare target and time features
data['click'] = data['click'].astype(int)
# Assume "hour" column is in YYYYMMDDhh format as string
data['hour'] = data['hour'].astype(str)
data['day']  = data['hour'].str[4:6].astype(int)
data['hour'] = data['hour'].str[6:8].astype(int)

# 3. Define feature lists
sparse_features = [
    'C1', 'banner_pos', 'site_id', 'site_domain', 'site_category',
    'app_id', 'app_domain', 'app_category', 'device_id', 'device_ip',
    'device_model', 'device_type', 'device_conn_type'
] + [f'C{i}' for i in range(14, 22)]
dense_features = ['hour', 'day']
target = ['click']

# 4. Fill missing values
data[sparse_features] = data[sparse_features].fillna('-1')
data[dense_features]  = data[dense_features].fillna(0)

# 5. Encode sparse categorical features
for feat in sparse_features:
    le = LabelEncoder()
    data[feat] = le.fit_transform(data[feat])

# 6. Scale dense features to [0,1]
scaler = MinMaxScaler()
data[dense_features] = scaler.fit_transform(data[dense_features])

# 7. Build feature columns for DeepFM
fixlen_feature_columns = [
    SparseFeat(feat, data[feat].nunique()) for feat in sparse_features
] + [
    DenseFeat(feat, 1) for feat in dense_features
]
feature_names = get_feature_names(fixlen_feature_columns)

# 8. Split into train/validation/test sets
train_val, test_df = train_test_split(data, test_size=0.2, random_state=42)
train_df, val_df = train_test_split(train_val, test_size=0.2, random_state=42)

train_input = {name: train_df[name] for name in feature_names}
val_input   = {name: val_df[name]   for name in feature_names}
test_input  = {name: test_df[name]  for name in feature_names}

y_train = train_df[target].values
y_val   = val_df[target].values
y_test  = test_df[target].values

# 9. Initialize and train DeepFM model
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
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
    train_input, y_train,
    validation_data=(val_input, y_val),
    batch_size=1024,
    epochs=1,
    verbose=2
)

# Save initial model weights
torch.save(model.state_dict(), MODEL_PATH)
print(f"Model saved to {MODEL_PATH}")

# Evaluate original performance on test set
pred_original = model.predict(test_input, batch_size=len(test_df))
orig_logloss  = log_loss(y_test, pred_original)
orig_auc      = roc_auc_score(y_test, pred_original)
print(f"Original LogLoss: {orig_logloss:.5f}, AUC: {orig_auc:.5f}")

# 10. Load feature ranking from CSV (assumes one column 'Selected_features')
feature_rank_df = pd.read_csv(FEATURE_RANK_CSV)
print(feature_rank_df.head())

results = []
all_features = sparse_features + dense_features

# 11. For top few ranked feature sets, mask and evaluate
top_n = min(4, len(feature_rank_df))
for idx in range(top_n):
    mask_list = ast.literal_eval(feature_rank_df.loc[idx, 'Selected_features'])
    # Mask features by zeroing their values in test input
    masked_input = {k: v.copy() for k, v in test_input.items()}
    for f_i in mask_list:
        feat = all_features[f_i]
        # Zero out sparse or dense as appropriate
        masked_input[feat] = np.zeros_like(masked_input[feat])
    # Predict with masked features
    pred_masked = model.predict(masked_input, batch_size=len(test_df))
    logloss_m = log_loss(y_test, pred_masked)
    auc_m     = roc_auc_score(y_test, pred_masked)
    print(f"Mask {mask_list}: LogLoss={logloss_m:.5f}, AUC={auc_m:.5f}")
    results.append([mask_list, 'Masked LogLoss', logloss_m])
    results.append([mask_list, 'Masked AUC',     auc_m])

# 12. Retrain model on unmasked features for each mask set and re-evaluate
for mask_list in results[::2]:  # each even entry is a 'Masked' entry
    mask_features = mask_list[0]
    unmasked = [f for i, f in enumerate(all_features) if i not in mask_features]
    # Prepare new feature columns
    new_sparse = [f for f in sparse_features if f in unmasked]
    new_dense  = [f for f in dense_features  if f in unmasked]
    new_fixlen = [SparseFeat(f, data[f].nunique()) for f in new_sparse] + [DenseFeat(f,1) for f in new_dense]
    new_names  = get_feature_names(new_fixlen)
    # Extract retrain data
    train_un = {n: train_df[n] for n in new_names}
    test_un  = {n: test_df[n]  for n in new_names}
    y_train_un = y_train
    y_test_un  = y_test
    # Build and train retrained model
    model_rt = DeepFM(
        linear_feature_columns=new_fixlen,
        dnn_feature_columns=new_fixlen,
        task='binary',
        l2_reg_embedding=1e-5,
        device=device
    )
    model_rt.compile('adagrad', 'binary_crossentropy', metrics=['binary_crossentropy','auc'])
    model_rt.fit(train_un, y_train_un, batch_size=1024, epochs=1, verbose=2)
    # Evaluate retrained
    pred_rt = model_rt.predict(test_un, batch_size=len(test_df))
    logloss_rt = log_loss(y_test_un, pred_rt)
    auc_rt     = roc_auc_score(y_test_un, pred_rt)
    print(f"Retrain w/o {mask_features}: LogLoss={logloss_rt:.5f}, AUC={auc_rt:.5f}")
    results.append([mask_features, 'Retrained LogLoss', logloss_rt])
    results.append([mask_features, 'Retrained AUC',     auc_rt])

# 13. Save all results to CSV
df_res = pd.DataFrame(results, columns=['Removed_Features','Metric','Value'])
df_res.to_csv(RESULT_PATH, index=False)
print(f"Results saved to {RESULT_PATH}")
