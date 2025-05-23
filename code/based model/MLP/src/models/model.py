import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dims, output_dim):
        super(MLP, self).__init__()
        layers = []
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.Tanh())
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, output_dim))
        layers.append(nn.Tanh())
        #layers.append(nn.Tanh())
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)

class RecommenderSystem(nn.Module):
    def __init__(self, user_num, item_num, embed_dim, feature_dim, hidden_dims):
        super(RecommenderSystem, self).__init__()
        self.user_embedding = nn.Embedding(user_num, embed_dim)
        self.item_embedding = nn.Embedding(item_num, embed_dim)
        #self.mlp = MLP(embed_dim + feature_dim, hidden_dims, embed_dim)
        self.mlp = MLP(feature_dim, hidden_dims, embed_dim)


    def forward(self, user_id, item_id, item_features):
        user_embed = self.user_embedding(user_id)
        item_embed = self.item_embedding(item_id)
        #x = torch.cat([item_embed, item_features], dim=-1)
        x = item_features
        return self.mlp(x), user_embed

    def Reasoning_get_user_embed(self, user_id):
        user_embed = self.user_embedding(user_id)
        return user_embed

    def Reasoning_get_item_embed(self, item_id, item_features):
        item_embed = self.item_embedding(item_id)
        #x = torch.cat([item_embed, item_features], dim=-1)
        x = item_features
        return self.mlp(x)

# class RecommenderSystem(nn.Module):
#     def __init__(self, user_num, item_num, embed_dim, feature_dim, hidden_dims):
#         super(RecommenderSystem, self).__init__()
#         self.user_embedding = nn.Embedding(user_num, embed_dim)
#         self.item_embedding = nn.Embedding(item_num, embed_dim)
#         self.feature_transform = nn.Linear(feature_dim, embed_dim)
#         self.mlp = MLP(embed_dim * 2, hidden_dims, embed_dim)

#     def forward(self, user_id, item_id, item_features):
#         user_embed = self.user_embedding(user_id)
#         item_embed = self.item_embedding(item_id)
#         transformed_features = self.feature_transform(item_features)
#         x = torch.cat([item_embed, transformed_features], dim=-1)
#         return self.mlp(x), user_embed

#     def Reasoning_get_user_embed(self, user_id):
#         user_embed = self.user_embedding(user_id)
#         return user_embed

#     def Reasoning_get_item_embed(self, item_id, item_features):
#         item_embed = self.item_embedding(item_id)
#         transformed_features = self.feature_transform(item_features)
#         x = torch.cat([item_embed, transformed_features], dim=-1)
#         return self.mlp(x)


