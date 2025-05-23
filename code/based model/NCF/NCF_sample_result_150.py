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

def train_recommendation_model(miss_features):
    seed=24
    setseed(seed)
    batch_size=1024
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    current_script_dir = os.path.dirname(os.path.abspath(__file__))
    print(device)
    
    # 加载数据集
    dataset = pd.read_pickle(current_script_dir + '/data/processed/dataset.pkl')
    dataset_item_feature = pd.read_pickle(current_script_dir + '/data/processed/dataset_item_feature.pkl')

    # 动态读取drop_columns
    drop_columns = miss_features
    drop_columns_miss_1 = [col + 1 for col in drop_columns]
    dataset_item_feature = dataset_item_feature.drop(dataset_item_feature.columns[drop_columns_miss_1], axis=1)

    # 数据映射
    dataset, dataset_item_feature = mapping_ItemID_UserID(dataset, dataset_item_feature)

    # 创建验证数据集
    All_User_Item = vail_dataset(dataset, dataset_item_feature)
    All_User_Item = torch.tensor(All_User_Item.to_numpy(dtype=np.float32), dtype=torch.float32)

    print("----------------------------------")
    print("All_User_Item is ready, shape is {}*{}".format(len(dataset['UserID'].unique()), dataset_item_feature.shape[0]))
    print("----------------------------------")
    
    # 连接特征
    dataset = connect_feature(dataset, dataset_item_feature)

    user_num = len(dataset['UserID'].unique())
    item_num = len(dataset['PositiveItemID'].unique())

    # 切分训练集和测试集
    train_data, test_data = train_test_split(dataset, test_size=0.2, random_state=20)

    # 创建用户-物品交互矩阵
    test_user_item_interactions_matrix = np.zeros((user_num, item_num))
    test_user_item_interactions_matrix[test_data['UserID'], test_data['PositiveItemID']] = 1

    train_user_item_interactions_matrix = np.zeros((user_num, item_num))
    train_user_item_interactions_matrix[train_data['UserID'], train_data['PositiveItemID']] = 1
    mask = train_user_item_interactions_matrix == 1

    # 创建自定义数据集和DataLoader
    train_dataset = CustomDataset(train_data)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    print(f"Train Dataset Length: {len(train_dataset)}")
    
    learning_rate=0.007
    num_epochs=30
    embedding_dim = 64
    item_feature_dim = dataset_item_feature.shape[1] - 1  # 物品特征的维度
    mlp_hidden_units = [256, 128]

    # 初始化模型
    model = NCF(user_num, item_num, embedding_dim, item_feature_dim, mlp_hidden_units)
    print(model)

    # 开始训练模型
    nDCG , recall, hit = train_model(
                            model=model,
                            train_loader=train_loader,
                            num_epochs=num_epochs,
                            learning_rate=learning_rate,
                            dense_feature_dim=item_feature_dim,  
                            device=device,
                            All_User_Item=All_User_Item,
                            test_user_item_interactions_matrix=test_user_item_interactions_matrix,
                            mask=mask
                            )
    return nDCG , recall, hit

csv_file_path_0 = '/home/sh0/S4068570/WWW25a/QC/sample_results/QA/150/baseline_sampling_results_NN.csv'
csv_file_path = '/home/sh0/S4068570/WWW25a/QC/sample_results/QA/150/NCF_sampling_results.csv'  # 替换为实际路径
df = pd.read_csv(csv_file_path_0)
df1 = pd.read_csv(csv_file_path)
combined_df = pd.concat([df, df1], ignore_index=True)
result = []

# 遍历每一行数据以获取 `selected_features`
for index, row in combined_df.iterrows():

    selected_features = ast.literal_eval(row['Selected_features'])  # 确保转换为列表类型
    nDCG , recall, hit = train_recommendation_model(selected_features)
    result.append({
        'metric': row['metric'],
        'k_value': row['k_value'],
        'run_number': row['run_number'],
        'nDCG': nDCG,
        'hit': recall,
        'recall': hit
    })

result_df = pd.DataFrame(result)
output_path = '/home/sh0/S4068570/WWW25a/QC/sample_metrics_result/QA/150/NCF_metrics_results_retrain.csv'  # 替换为实际路径
result_df.to_csv(output_path, index=False)

# print("all metrics 计算完成，结果已保存到文件。")