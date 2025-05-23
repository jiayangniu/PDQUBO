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
# Set seed
set_seed(42)

batch_size = 1024 * 4
device = torch.device('cuda:2' if torch.cuda.is_available() else 'cpu')
current_script_dir = os.path.dirname(os.path.abspath(__file__))

# load dataset
dataset = pd.read_pickle(current_script_dir + '/data/processed/dataset_500.pkl')
dataset_item_feature = pd.read_pickle(current_script_dir + '/data/processed/dataset_item_feature_500.pkl')

# mapping dataset, dataset_item_feature 
dataset, dataset_item_feature = mapping_ItemID_UserID(dataset, dataset_item_feature)
#creat vail_dataset
All_User, All_Item_feature = vail_dataset(dataset, dataset_item_feature)
#connect dataset
dataset = connect_feature(dataset, dataset_item_feature)

user_num = len(dataset['UserID'].unique())
item_num = len(dataset['PositiveItemID'].unique())

# split the data set for trainset and testset
train_data, test_data = train_test_split(dataset, test_size=0.2, random_state=20)

# get test_data_interactions
test_user_item_interactions_matrix = np.zeros((user_num, item_num))
test_user_item_interactions_matrix[test_data['UserID'], test_data['PositiveItemID']] = 1

train_user_item_interactions_matrix = np.zeros((user_num, item_num))
train_user_item_interactions_matrix[train_data['UserID'], train_data['PositiveItemID']] = 1
mask = train_user_item_interactions_matrix == 1

# CustomDataset is predefined by myself

train_dataset = CustomDataset(train_data)
test_dataset = CustomDataset(test_data)

# Create DataLoader
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

print(f"Train Dataset Length: {len(train_dataset)}")
print(f"Test Dataset Length: {len(test_dataset)}")

#user_num and item_num is max ID of UserID and ItemID
#embed_dim is embed_dim of UserID and ItemID 
#hidden_dims contains dims for each hidden layer
#feature_dim is num of feature

embed_dim = 64
feature_dim = 500
hidden_dims = []
num_epochs = 10
learning_rate = 0.07
k = 10
miss_feature_id = 500

model = RecommenderSystem(user_num, item_num, embed_dim, feature_dim, hidden_dims)
model_path = '/home/sh0/S4068570/WWW25a/NN-based-modal/saved_models/best_500_mlp_model_epoch_0.1401.pth'
state_dict = torch.load(model_path, map_location=device, weights_only=True)  # 使用 weights_only=True
model.load_state_dict(state_dict)  # 将模型权重加载到模型中
model = model.to(device)

# 将 test_user_item_interactions_matrix 和 mask 移动到 GPU
test_user_item_interactions_matrix = torch.tensor(test_user_item_interactions_matrix).to(device)
mask = torch.tensor(mask).to(device)

# 计算 base nDCG, recall@k 和 hit@k
all_preds = evaluate_model(model, All_User, All_Item_feature, device)  # all_preds 在 GPU 上
all_preds[mask] = 0  # 处理 mask 在 GPU 上
nDCG = cal_nDCG(test_user_item_interactions_matrix.cpu().numpy(), all_preds.cpu().numpy(), k)  # nDCG 计算时 test_user_item_interactions_matrix 也在 GPU 上
recall_at_k = calculate_recall_at_k(test_user_item_interactions_matrix, all_preds, k)  # recall 和 hit 计算在 GPU 上
hit_at_k = calculate_hit_at_k(test_user_item_interactions_matrix, all_preds, k)  # 确保 all_preds 和 matrix 在同一个设备上

# 基准指标
base_nDCG = nDCG
base_recall = recall_at_k
base_hit = hit_at_k
print(f'Base nDCG: {base_nDCG:.4f}, Recall@{k}: {base_recall:.4f}, Hit@{k}: {base_hit:.4f}')

All_Item_feature = All_Item_feature.cpu()
csv_file_path_0 = '/home/sh0/S4068570/WWW25a/QC/sample_results/SGD/500/baseline_sampling_results_NN_500.csv'
csv_file_path = '/home/sh0/S4068570/WWW25a/QC/sample_results/SGD/500/NN_sampling_results_500.csv'  # 替换为实际路径
df = pd.read_csv(csv_file_path)
df1 = pd.read_csv(csv_file_path_0)
combined_df = pd.concat([df, df1], ignore_index=True)
result = []
# 遍历每一行数据以获取 `selected_features`
for index, row in combined_df.iterrows():

    selected_features = ast.literal_eval(row['Selected_features'])  # 确保转换为列表类型
    smallest_indices = selected_features
    adjusted_indices = [i + 1 for i in smallest_indices]
    # 掩蔽特征
    All_Item_feature_copy = copy.deepcopy(All_Item_feature)
    All_Item_feature_copy[:, adjusted_indices] = 0
    
    # 进行评估
    all_preds = evaluate_model(model, All_User, All_Item_feature_copy, device)  # 确保在相同设备上进行
    all_preds[mask] = 0  # 应用 mask
    
    # 计算 nDCG, Recall@k, Hit@k
    nDCG = cal_nDCG(test_user_item_interactions_matrix.cpu().numpy(), all_preds.cpu().numpy(), k)
    recall = calculate_recall_at_k(test_user_item_interactions_matrix, all_preds, k)
    hit = calculate_hit_at_k(test_user_item_interactions_matrix, all_preds, k)
        
    result.append({
        'metric': row['metric'],
        'k_value': row['k_value'],
        'run_number': row['run_number'],
        'nDCG': nDCG,
        'hit': recall,
        'recall': hit
    })

# 保存 nDCG 结果为 CSV 文件
result_df = pd.DataFrame(result)
output_path = '/home/sh0/S4068570/WWW25a/QC/sample_metrics_result/SGD/500/NN_metrics_results.csv'  # 替换为实际路径
result_df.to_csv(output_path, index=False)

print("all metrics 计算完成，结果已保存到文件。")

