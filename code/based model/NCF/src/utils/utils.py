import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from data.datasets import CustomDataset
import itertools
import os

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
current_script_dir = os.path.dirname(os.path.abspath(__file__))
#
def split_pos_neg_batch(batch, columns_to_extract_pos, columns_to_extract_neg):
  pos_batch = batch[:, columns_to_extract_pos]
  neg_batch = batch[:, columns_to_extract_neg]
  return pos_batch, neg_batch

def connect_feature(dataset, dataset_item_feature):
  dataset_item_feature = dataset_item_feature.rename(columns={'ItemID': 'PositiveItemID'})
  dataset = pd.merge(dataset, dataset_item_feature, on='PositiveItemID', how='left')
  dataset_item_feature = dataset_item_feature.rename(columns={'PositiveItemID': 'NegativeItemID'})
  dataset = pd.merge(dataset, dataset_item_feature, on='NegativeItemID', how='left')
  #return torch.tensor(pos_dataset.to_numpy().astype('float32'))
  return dataset

def mapping_ItemID_UserID(dataset, dataset_item_feature):
  dataset_ItemID_unique = dataset['PositiveItemID'].unique()
  dataset_item_feature_ItemID_unique = dataset_item_feature['ItemID'].unique()
  dataset_ItemID_unique.sort()
  dataset_item_feature_ItemID_unique.sort()
  if np.array_equal(dataset_ItemID_unique, dataset_item_feature_ItemID_unique) == False:
    raise ValueError("The dataset and dataset_item_feature do not match the itemID sequence and cannot map the ItemID")
  
  original_item_id = dataset_item_feature.ItemID.unique()
  new_item_id = list(range(original_item_id.shape[0]))
  mapped_item_id = dict(zip(original_item_id, new_item_id))
  dataset_item_feature.loc[:, 'ItemID'] = dataset_item_feature['ItemID'].map(mapped_item_id).values
  dataset.loc[:, 'PositiveItemID'] = dataset['PositiveItemID'].map(mapped_item_id).values
  dataset.loc[:, 'NegativeItemID'] = dataset['NegativeItemID'].map(mapped_item_id).values

  original_user_id = dataset.UserID.unique()
  new_user_id = list(range(original_user_id.shape[0]))
  mapped_user_id = dict(zip(original_user_id, new_user_id))
  dataset.loc[:, 'UserID'] = dataset['UserID'].map(mapped_user_id).values

  return dataset, dataset_item_feature

def vail_dataset(dataset, dataset_item_feature):
  All_User = dataset['UserID'].unique()
  All_Item = dataset_item_feature['ItemID'].unique()
  user_item_tuples = list(itertools.product(All_User, All_Item))
  All_User_Item = pd.DataFrame(user_item_tuples, columns=['UserID', 'ItemID'])
  All_User_Item = pd.merge(All_User_Item, dataset_item_feature, on='ItemID', how='left')
  return All_User_Item

def Cal_pre_score(Item_embed, User_embed):

  return torch.sum(Item_embed * User_embed, dim=1)

def Cal_Cross_multi(All_features_embed, All_user_embed):

  All_features_embed_expanded = All_features_embed.unsqueeze(0)
  All_user_embed_expanded = All_user_embed.unsqueeze(1)  
  cross_dot_product = torch.sum(All_user_embed_expanded * All_features_embed_expanded, dim=2)  

  return cross_dot_product

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False




