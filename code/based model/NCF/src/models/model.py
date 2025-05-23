import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np

class DNN(nn.Module):
    def __init__(self, user_num, item_num, embedding_dim, item_feature_dim, dnn_hidden_units, dnn_dropout=0.2):
        super(DNN, self).__init__()

        # Embedding layers for user_id and item_id
        self.user_embedding = nn.Embedding(user_num, embedding_dim)
        self.item_embedding = nn.Embedding(item_num, embedding_dim)

        # Additional feature embedding for items
        self.item_feature_linear = nn.Linear(item_feature_dim, embedding_dim)

        # DNN part for learning interaction between user and item
        self.dnn_input_size = embedding_dim * 2  # For user and item embedding concatenation
        dnn_layers = []
        hidden_units = [self.dnn_input_size] + dnn_hidden_units
        for i in range(len(hidden_units) - 1):
            dnn_layers.append(nn.Linear(hidden_units[i], hidden_units[i + 1]))
            dnn_layers.append(nn.ReLU())
            dnn_layers.append(nn.Dropout(dnn_dropout))
        self.dnn = nn.Sequential(*dnn_layers)
        self.dnn_output = nn.Linear(hidden_units[-1], 1)

        # Bias term
        self.bias = nn.Parameter(torch.zeros((1,)))

        self.init_weights()

    def init_weights(self):
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        nn.init.xavier_uniform_(self.item_feature_linear.weight)
        nn.init.xavier_uniform_(self.dnn_output.weight)
        for layer in self.dnn:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)

    def forward(self, user_id, item_id, item_features):
        # Embedding lookup
        user_embed = self.user_embedding(user_id)
        item_embed = self.item_embedding(item_id)

        # Project item features into the same embedding space
        item_feature_embed = self.item_feature_linear(item_features)

        # Combine item embeddings and item features
        item_combined_embed = item_embed + item_feature_embed

        # DNN part for interaction learning
        dnn_input = torch.cat([user_embed, item_combined_embed], dim=1)
        dnn_output = self.dnn(dnn_input)
        dnn_output = self.dnn_output(dnn_output)

        # Final output
        logit = dnn_output + self.bias
        # output = torch.sigmoid(logit)

        return logit
    
class NCF(nn.Module):
    def __init__(self, user_num, item_num, embedding_dim, item_feature_dim, mlp_hidden_units, mlp_dropout=0.2):
        super(NCF, self).__init__()

        # Embedding layers for GMF part
        self.gmf_user_embedding = nn.Embedding(user_num, embedding_dim)
        self.gmf_item_embedding = nn.Embedding(item_num, embedding_dim)

        # Embedding layers for MLP part
        self.mlp_user_embedding = nn.Embedding(user_num, embedding_dim)
        self.mlp_item_embedding = nn.Embedding(item_num, embedding_dim)

        # Linear transformation for item features (to map it to the embedding space)
        self.item_feature_linear = nn.Linear(item_feature_dim, embedding_dim)

        # MLP part: Define MLP layers
        mlp_layers = []
        input_size = embedding_dim * 2  # User and item embeddings are concatenated
        hidden_units = [input_size] + mlp_hidden_units
        for i in range(len(hidden_units) - 1):
            mlp_layers.append(nn.Linear(hidden_units[i], hidden_units[i + 1]))
            mlp_layers.append(nn.ReLU())
            mlp_layers.append(nn.Dropout(mlp_dropout))
        self.mlp = nn.Sequential(*mlp_layers)

        # Prediction layer
        final_input_size = embedding_dim + mlp_hidden_units[-1]  # GMF + MLP output concatenated
        self.predict_layer = nn.Linear(final_input_size, 1)

        # Bias term
        self.bias = nn.Parameter(torch.zeros((1,)))

        self.init_weights()

    def init_weights(self):
        # Initialize weights
        nn.init.xavier_uniform_(self.gmf_user_embedding.weight)
        nn.init.xavier_uniform_(self.gmf_item_embedding.weight)
        nn.init.xavier_uniform_(self.mlp_user_embedding.weight)
        nn.init.xavier_uniform_(self.mlp_item_embedding.weight)
        nn.init.xavier_uniform_(self.item_feature_linear.weight)
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
        nn.init.xavier_uniform_(self.predict_layer.weight)

    def forward(self, user_id, item_id, item_feature):
        # GMF part: Element-wise product of user embedding and item embedding
        gmf_user_embedding = self.gmf_user_embedding(user_id)
        gmf_item_embedding = self.gmf_item_embedding(item_id)

        # Map item features to the same dimension as embeddings and add to item embedding
        item_feature_embedding = self.item_feature_linear(item_feature)
        gmf_item_embedding = gmf_item_embedding + item_feature_embedding

        gmf_output = torch.mul(gmf_user_embedding, gmf_item_embedding)

        # MLP part: Concatenate user embedding and item embedding (with feature embedding)
        mlp_user_embedding = self.mlp_user_embedding(user_id)
        mlp_item_embedding = self.mlp_item_embedding(item_id)
        mlp_item_embedding = mlp_item_embedding + item_feature_embedding

        mlp_input = torch.cat([mlp_user_embedding, mlp_item_embedding], dim=1)
        mlp_output = self.mlp(mlp_input)

        # Concatenate GMF and MLP outputs
        final_input = torch.cat([gmf_output, mlp_output], dim=1)

        # Predict score
        output = self.predict_layer(final_input) + self.bias
        # output = torch.sigmoid(output)  # Optional: apply sigmoid if predicting a probability

        return output