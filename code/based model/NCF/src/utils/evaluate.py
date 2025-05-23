import numpy as np
import torch
import copy


def evaluate_model_single(model, All_User_Item, device):
    """Evaluate the model on a single user-item interaction tensor."""
    model.eval()
    All_User_Item = All_User_Item.to(device)
    UserID = All_User_Item[:, 0]
    ItemID = All_User_Item[:, 1]
    dense_features = All_User_Item[:, 2:]

    with torch.no_grad():
        all_pre_score = model(
            UserID.to(torch.int64), 
            ItemID.to(torch.int64), 
            dense_features
        )
        if torch.isnan(all_pre_score).any():
            raise ValueError("pre_score contains NaN values")

    return all_pre_score


def train_evaluate_model(model, part_1, part_2):
    """Perform multi-GPU inference by splitting data and combining predictions."""
    # Move a copy of the model to a second GPU
    device_1 = torch.device('cuda:1')
    model_1 = copy.deepcopy(model).to(device_1)

    model.eval()
    model_1.eval()

    with torch.no_grad():
        # Perform inference separately on the two GPUs
        all_pre_score_1 = model(
            part_1[:, 0].to(torch.int32), 
            part_1[:, 1].to(torch.int32), 
            part_1[:, 2:]
        )
        all_pre_score_2 = model_1(
            part_2[:, 0].to(torch.int32), 
            part_2[:, 1].to(torch.int32), 
            part_2[:, 2:]
        )

        # Check for NaN values in predictions
        if torch.isnan(all_pre_score_1).any() or torch.isnan(all_pre_score_2).any():
            raise ValueError("pre_score contains NaN values")

    # Combine all predicted scores
    all_pre_score = torch.cat([
        all_pre_score_1.to(device_1), 
        all_pre_score_2
    ], dim=0)

    return all_pre_score


def evaluate_model(model, model_1, part_1, part_2, device_0, device_1):
    """Evaluate the model split across two GPUs and combine the results."""
    model.eval()
    model_1.eval()

    with torch.no_grad():
        # Perform inference separately on each GPU
        all_pre_score_1 = model(
            part_1[:, 0].to(torch.int32), 
            part_1[:, 1].to(torch.int32), 
            part_1[:, 2:]
        )
        all_pre_score_2 = model_1(
            part_2[:, 0].to(torch.int32), 
            part_2[:, 1].to(torch.int32), 
            part_2[:, 2:]
        )

        # Check for NaN values
        if torch.isnan(all_pre_score_1).any() or torch.isnan(all_pre_score_2).any():
            raise ValueError("pre_score contains NaN values")

    # Concatenate predictions from both GPUs back to the primary device
    all_pre_score = torch.cat([
        all_pre_score_1, 
        all_pre_score_2.to(device_0)
    ], dim=0)

    return all_pre_score


def evaluate_ndcg(model, model_1, part_1, part_2, mask_1, mask_2, device_0, device_1):
    """Compute predictions with two masked features zeroed out for nDCG evaluation."""
    model.eval()
    model_1.eval()

    # Clone tensors to avoid modifying the originals
    part_1_copy = part_1.clone()
    part_2_copy = part_2.clone()

    # Zero out the specified feature columns in the cloned tensors
    part_1_copy[:, mask_1 + 2] = 0
    part_1_copy[:, mask_2 + 2] = 0
    part_2_copy[:, mask_1 + 2] = 0
    part_2_copy[:, mask_2 + 2] = 0

    with torch.no_grad():
        # Perform inference on each GPU with masked inputs
        all_pre_score_1 = model(
            part_1_copy[:, 0].to(torch.int32), 
            part_1_copy[:, 1].to(torch.int32), 
            part_1_copy[:, 2:]
        )
        all_pre_score_2 = model_1(
            part_2_copy[:, 0].to(torch.int32), 
            part_2_copy[:, 1].to(torch.int32), 
            part_2_copy[:, 2:]
        )

        # Check for NaN values
        if torch.isnan(all_pre_score_1).any() or torch.isnan(all_pre_score_2).any():
            raise ValueError("pre_score contains NaN values")

    # Combine all predictions back to primary device for nDCG
    all_pre_score = torch.cat([
        all_pre_score_1, 
        all_pre_score_2.to(device_0)
    ], dim=0)

    return all_pre_score
