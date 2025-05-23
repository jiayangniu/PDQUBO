import pandas as pd
import torch
from src.utils.utils import split_pos_neg_batch
from src.utils.loss_functions import BPRLoss
from src.utils.evaluate import evaluate_model, train_evaluate_model
from src.utils.metrics import cal_nDCG, calculate_recall_at_k, calculate_hit_at_k
from tqdm import tqdm
import os

def train_model(model, train_loader, num_epochs, learning_rate, dense_feature_dim, device,
                All_User_Item, test_user_item_interactions_matrix, mask):
    
    model = model.to(device)
    device_1 = torch.device('cuda:1')
    num_rows = All_User_Item.size(0)
    half_rows = num_rows // 2
    # Split the user-item tensor so half stays on each GPU
    part_1 = All_User_Item[:half_rows, :].to(device)
    part_2 = All_User_Item[half_rows:, :].to(device_1)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=0.0003)
    bpr_loss = BPRLoss().to(device)
    # Define which columns correspond to user/item and dense features
    columns_to_extract_pos = [0, 1] + list(range(3, 3 + dense_feature_dim))
    columns_to_extract_neg = [0, 2] + list(range(3 + dense_feature_dim, 3 + dense_feature_dim * 2))
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=1)

    # Initialize best metrics for tracking
    best_nDCG = -float('inf')  # start with a very low nDCG
    best_epoch = -1            # store the epoch with best performance
    
    model_save_path = './saved_models/'  
    os.makedirs(model_save_path, exist_ok=True)  # create save dir if missing
    
    for epoch in tqdm(range(num_epochs)):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            pos_batch, neg_batch = split_pos_neg_batch(batch, columns_to_extract_pos, columns_to_extract_neg)
            pos_batch, neg_batch = pos_batch.to(device), neg_batch.to(device)
            pos_UserID, neg_UserID = pos_batch[:, 0], neg_batch[:, 0]
            pos_ItemID, neg_ItemID = pos_batch[:, 1], neg_batch[:, 1]
            pos_dense_features, neg_dense_features = pos_batch[:, 2:], neg_batch[:, 2:]

            optimizer.zero_grad()
            pos_score = model(pos_UserID.long(), pos_ItemID.long(), pos_dense_features)
            neg_score = model(neg_UserID.long(), neg_ItemID.long(), neg_dense_features)
            loss = bpr_loss(pos_score, neg_score)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        # Validation step
        avg_loss = total_loss / len(train_loader)
        all_preds = train_evaluate_model(model, part_1, part_2)
        # Reshape to user×item prediction matrix
        all_preds = all_preds.reshape(test_user_item_interactions_matrix.shape)

        # Apply mask to remove seen interactions
        mask_tensor = torch.from_numpy(mask).to(all_preds.device)
        all_preds[mask_tensor] = 0

        # Compute recall@10 and hit@10 first (using tensor ops)
        test_tensor = torch.tensor(test_user_item_interactions_matrix, dtype=torch.float32).to(all_preds.device)
        recall = calculate_recall_at_k(test_tensor, all_preds, 10)
        hit    = calculate_hit_at_k(test_tensor, all_preds, 10)

        # Then compute nDCG to minimize overhead
        nDCG = cal_nDCG(test_user_item_interactions_matrix, all_preds.cpu().numpy(), 10)

        # Save model if nDCG improved
        if nDCG > best_nDCG:
            best_nDCG = nDCG
            best_recall = recall
            best_hit    = hit
            best_epoch  = epoch + 1
            torch.save(model.state_dict(),
                       os.path.join(model_save_path, f'best_50_model_epoch_{best_epoch}.pth'))
            print(f'New best model saved at epoch {best_epoch} with nDCG: {best_nDCG:.4f}')

        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}, '
              f'nDCG: {nDCG:.4f}, recall: {recall:.4f}, hit: {hit:.4f}')
        
        scheduler.step()

    print(f'Training completed. Best nDCG: {best_nDCG:.4f} at epoch {best_epoch}')
    return best_nDCG, best_recall, best_hit