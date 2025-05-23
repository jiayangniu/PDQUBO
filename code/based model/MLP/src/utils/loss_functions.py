# 自定义损失函数
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

class BPRLoss(nn.Module):
    def __init__(self):
        super(BPRLoss, self).__init__()

    def forward(self, pos_scores, neg_scores):
      
        pos_scores = torch.clamp(pos_scores, min=1e-10, max=1e+10)
        neg_scores = torch.clamp(neg_scores, min=1e-10, max=1e+10)
        
        return -torch.mean(torch.log(torch.sigmoid(pos_scores - neg_scores)))

    def forward(self, pos_scores, neg_scores):

        pos_scores = torch.clamp(pos_scores, min=1e-10, max=1e+10)
        neg_scores = torch.clamp(neg_scores, min=1e-10, max=1e+10)
    
        diff = pos_scores - neg_scores
        stable_diff = torch.clamp(diff, min=-88.0, max=88.0)  # Clamping to avoid overflow in exp
        log_sig_diff = -torch.nn.functional.softplus(-stable_diff)
    
        if torch.isnan(log_sig_diff).any():
            print("NaN detected in log_sig_diff")
    
        return -torch.mean(log_sig_diff)