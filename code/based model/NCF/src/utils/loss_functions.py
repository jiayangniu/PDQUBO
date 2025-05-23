# 自定义损失函数
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

class BPRLoss(nn.Module):
    def __init__(self):
        super(BPRLoss, self).__init__()

    def forward(self, pos_scores, neg_scores):
        diff = pos_scores - neg_scores
        # stable_diff = torch.clamp(diff, min=1e-10, max=1e+10)  # Clamping to avoid overflow in exp
        log_sig_diff = torch.nn.functional.logsigmoid(diff)
        if torch.isnan(log_sig_diff).any():
            print("NaN detected in log_sig_diff")
        return -torch.mean(log_sig_diff)