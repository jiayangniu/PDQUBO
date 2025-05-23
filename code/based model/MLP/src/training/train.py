import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from data.datasets import CustomDataset
from src.utils.utils import connect_feature, Cal_pre_score, split_pos_neg_batch
from src.models.model import RecommenderSystem
from src.utils.loss_functions import BPRLoss
from src.utils.evaluate import evaluate_model, evaluate_model_CF
from src.utils.metrics import cal_nDCG, calculate_recall_at_k, calculate_hit_at_k
from tqdm import tqdm
import os
import time


def initialize_weights(model):
    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)


def train_model(model, train_loader, num_epochs, learning_rate, dataset_item_feature, device, 
                              All_User, All_Item_feature, test_user_item_interactions_matrix, miss_feature_id, mask):
    model = model.to(device)
    initialize_weights(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=0.0007)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size= 10, gamma=0.5)
    bpr_loss = BPRLoss().to(device)
    elapsed_time = 0
    best_nDCG = 0.0  # stores the highest nDCG value
    best_model_state = None  # stores the parameters of the best model
    model_save_path = './saved_models/'  # path to save model checkpoints
    os.makedirs(model_save_path, exist_ok=True)  # create directory if it doesn't exist
    if miss_feature_id != -1:
        columns_to_extract_pos = [0, 1] + list(range(3, miss_feature_id + 3)) + list(range(miss_feature_id + 4, 153))
        columns_to_extract_neg = [0, 2] + list(range(153, miss_feature_id + 153)) + list(range(miss_feature_id + 154, 303))
    else:
        columns_to_extract_pos = [0, 1] + list(range(3, 3 + (dataset_item_feature.shape[1] - 1)))
        columns_to_extract_neg = [0, 2] + list(range(3 + (dataset_item_feature.shape[1] - 1), 3 + (dataset_item_feature.shape[1] - 1) * 2))
    
    # convert test matrix and mask to tensors on the device
    test_user_item_interactions_matrix = torch.tensor(test_user_item_interactions_matrix).to(device)
    mask = torch.tensor(mask).to(device)

    for epoch in tqdm(range(num_epochs)):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            pos_batch, neg_batch = split_pos_neg_batch(batch, columns_to_extract_pos, columns_to_extract_neg)
            pos_UserID, neg_UserID = pos_batch[:, 0], neg_batch[:, 0]
            pos_ItemID, neg_ItemID = pos_batch[:, 1], neg_batch[:, 1]
            pos_features, neg_features = pos_batch[:, 2:], neg_batch[:, 2:]

            optimizer.zero_grad()
            pos_features_embed, pos_user_embed = model(pos_UserID.to(torch.int64), pos_ItemID.to(torch.int64), pos_features)
            neg_features_embed, neg_user_embed = model(neg_UserID.to(torch.int64), neg_ItemID.to(torch.int64), neg_features)
            pos_score = Cal_pre_score(pos_features_embed, pos_user_embed)
            neg_score = Cal_pre_score(neg_features_embed, neg_user_embed)
            loss = bpr_loss(pos_score, neg_score)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        all_preds = evaluate_model(model, All_User, All_Item_feature, device)  # all_preds should already be on the device
        all_preds[mask] = 0  # apply mask on the same device
        
        # compute nDCG, Recall@10, and Hit@10
        nDCG = cal_nDCG(test_user_item_interactions_matrix.cpu().numpy(), all_preds.cpu().numpy(), 10)
        recall_at_10 = calculate_recall_at_k(test_user_item_interactions_matrix, all_preds, 10)
        hit_at_10 = calculate_hit_at_k(test_user_item_interactions_matrix, all_preds, 10)

        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}, nDCG: {nDCG:.4f}, Recall@10: {recall_at_10:.4f}, Hit@10: {hit_at_10:.4f}')
        
        # save model parameters if nDCG improved
        if nDCG > best_nDCG:
            best_nDCG = nDCG
            best_model_state = model.state_dict().copy()  # copy the model's state_dict
            torch.save(best_model_state, os.path.join(model_save_path, f'best_150_mlp_model_epoch.pth'))  # save best model immediately
            print(f'Best model saved with nDCG: {best_nDCG:.4f}')

        scheduler.step()
