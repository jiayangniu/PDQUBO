import pandas as pd
import numpy as np
import torch
import copy
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from data.datasets import CustomDataset
from src.utils.utils import connect_feature, mapping_ItemID_UserID, vail_dataset
from src.models.model import DNN, NCF
from src.config import setseed
from src.training.train import train_model
from src.utils.evaluate import evaluate_model, evaluate_ndcg
from src.utils.metrics import cal_nDCG, calculate_recall_at_k, calculate_hit_at_k
from tqdm import tqdm
import os
import ast
seed = 24
batch_size = 1024
setseed(seed)

device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
current_script_dir = os.path.dirname(os.path.abspath(__file__))
print(device)
# load dataset
dataset = pd.read_pickle(current_script_dir + '/data/processed/dataset.pkl')
dataset_item_feature = pd.read_pickle(current_script_dir + '/data/processed/dataset_item_feature.pkl')
# mapping dataset, dataset_item_feature 
dataset, dataset_item_feature = mapping_ItemID_UserID(dataset, dataset_item_feature)

#creat vail_dataset
All_User_Item = vail_dataset(dataset, dataset_item_feature)
# All_User_Item.to_pickle(current_script_dir + '/data/processed/All_User_Item.pkl')
# All_User_Item =  pd.read_pickle(current_script_dir + '/data/processed/All_User_Item.pkl')
All_User_Item = torch.tensor(All_User_Item.to_numpy(dtype = np.float32), dtype = torch.float32)

print("----------------------------------")
print("All_User_Item is ready, shape is {}*{}".format(len(dataset['UserID'].unique()), dataset_item_feature.shape[0]))
print("----------------------------------")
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

#CustomDataset is predefined by myself
train_dataset = CustomDataset(train_data)
# All_User_Item_Set = CustomDataset(All_User_Item)


# Create DataLoader
train_loader = DataLoader(train_dataset, batch_size = batch_size, shuffle = True)
# All_User_Item_loader = DataLoader(All_User_Item_Set, batch_size = 857736 * 5, shuffle = False)

print(f"Train Dataset Length: {len(train_dataset)}")

embedding_dim = 64
item_feature_dim = dataset_item_feature.shape[1] - 1  # 物品特征的维度
mlp_hidden_units = [256, 128]
num_epochs = 30
learning_rate = 0.007

model = NCF(user_num, item_num, embedding_dim, item_feature_dim, mlp_hidden_units)
print(model)
# train_model(
#     model=model,
#     train_loader=train_loader,
#     num_epochs=num_epochs,
#     learning_rate=learning_rate,
#     dense_feature_dim=item_feature_dim,  
#     device=device,
#     All_User_Item=All_User_Item,
#     test_user_item_interactions_matrix=test_user_item_interactions_matrix,
#     mask=mask
# )

# Load model
model_path = '/home/sh0/S4068570/WWW25a/NCF/saved_models/best_150_NCF_model_epoch_0.1336.pth'
model.load_state_dict(torch.load(model_path))

# Prepare the devices
device_0 = torch.device('cuda:1')
device_1 = torch.device('cuda:2')

# 将模型副本移动到 device_1 上
model_1 = copy.deepcopy(model).to(device_1)

# 模型转移到 device_0
model.to(device_0)

num_rows = All_User_Item.size(0)
half_rows = num_rows // 2

# Split the data into two parts, each part assigned to a different device
part_1 = All_User_Item[:half_rows, :].to(device_0)
part_2 = All_User_Item[half_rows:, :].to(device_1)

# Evaluate the model on part_1 and part_2
all_preds = evaluate_model(model, model_1, part_1, part_2, device_0, device_1)
all_preds = all_preds.reshape(test_user_item_interactions_matrix.shape[0], test_user_item_interactions_matrix.shape[1])

# Masking the predictions
mask = torch.from_numpy(mask).to(all_preds.device)
all_preds[mask] = 0

# Converting test interaction matrix to tensor
test_user_item_interactions_matrix_tensor = torch.tensor(test_user_item_interactions_matrix, dtype=torch.float32).to(all_preds.device)

# Calculating base recall and hit first
base_recall = calculate_recall_at_k(test_user_item_interactions_matrix_tensor, all_preds, 10)
base_hit = calculate_hit_at_k(test_user_item_interactions_matrix_tensor, all_preds, 10)

# Now calculate base nDCG
base_nDCG = cal_nDCG(test_user_item_interactions_matrix, all_preds.cpu().numpy(), 10)

print("Base nDCG:", base_nDCG)
print("Base recall:", base_recall)
print("Base hit:", base_hit)

part_1 = part_1.cpu()
part_2 = part_2.cpu()
# csv_file_path_0 = '/home/sh0/S4068570/WWW25a/QC/sample_results/Hybrid/150/baseline_sampling_results_NN.csv'
csv_file_path = '/home/sh0/S4068570/WWW25a/QC/sample_results/SGD/150/BST_sampling_results_NN.csv'  # 替换为实际路径
df = pd.read_csv(csv_file_path)
# df1 = pd.read_csv(csv_file_path_0)
# combined_df = pd.concat([df, df1], ignore_index=True)
result = []

# 遍历每一行数据以获取 `selected_features`
for index, row in df.iterrows():

    selected_features = ast.literal_eval(row['Selected_features'])  # 确保转换为列表类型
    smallest_indices = selected_features
    adjusted_indices = [i + 2 for i in smallest_indices]
    # 掩蔽特征
    part_1_copy = part_1.clone()  # 克隆张量，而不是深拷贝
    part_2_copy = part_2.clone()
    part_1_copy[:, adjusted_indices] = 0
    part_2_copy[:, adjusted_indices] = 0
    part_1_copy = part_1_copy.to(device_0)
    part_2_copy = part_2_copy.to(device_1)
    
    # 进行评估
    all_preds = evaluate_model(model, model_1, part_1_copy, part_2_copy, device_0, device_1)  # 确保在相同设备上进行
    all_preds = all_preds.reshape(test_user_item_interactions_matrix.shape[0], test_user_item_interactions_matrix.shape[1])
    all_preds[mask] = 0  # 应用 mask
    
    # 计算 nDCG, Recall@k, Hit@k
    nDCG = cal_nDCG(test_user_item_interactions_matrix, all_preds.cpu().numpy(), 10)
    recall = calculate_recall_at_k(test_user_item_interactions_matrix_tensor, all_preds, 10)
    hit = calculate_hit_at_k(test_user_item_interactions_matrix_tensor, all_preds, 10)
        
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
output_path = '/home/sh0/S4068570/WWW25a/QC/sample_metrics_result/SGD/150/NCF_metrics_results_BST.csv'  # 替换为实际路径
result_df.to_csv(output_path, index=False)

print("all metrics 计算完成，结果已保存到文件。")

# 读取 nDCG 结果的 CSV 文件
csv_path = '/home/sh0/S4068570/WWW25a/QC/sample_metrics_result/SGD/150/NCF_metrics_results_BST.csv'  # 替换为实际路径
df = pd.read_csv(csv_path)

# 使用 groupby 按 'metric' 和 'k_value' 分组，并计算 'nDCG', 'hit', 'recall' 的平均值
avg_metrics = df.groupby(['metric', 'k_value'], as_index=False).agg({
    'nDCG': 'mean',
    'hit': 'mean',
    'recall': 'mean'
})
# 保存平均结果为 CSV 文件，保留 'metric' 和 'k_value' 列
output_path = '/home/sh0/S4068570/WWW25a/QC/group_metrics/SGD/150/NCF_metrics_results_BST.csv'  # 替换为实际路径
avg_metrics.to_csv(output_path, index=False, columns=['metric', 'k_value', 'nDCG', 'hit', 'recall'])

print("平均 nDCG, hit, recall 计算完成，结果已保存到文件。")


