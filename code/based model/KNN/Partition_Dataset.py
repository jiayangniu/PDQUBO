import torch
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
import numpy as np
import random
from tqdm import tqdm
from sklearn.metrics import ndcg_score


user_item_interactions = pd.read_csv('/……/……/URM.csv')
item_features = pd.read_csv("/……/……/150_ICM.csv")
item_features_500 = pd.read_csv("/……/……/500_ICM.csv")
# selected_num = 5000
# selected_itemid = list(range(selected_num))
selected_itemid = list(range(6000)) + list(range(17000,18000))
user_item_interactions = user_item_interactions[user_item_interactions['ItemID'].isin(selected_itemid)]
item_features = item_features[item_features['ItemID'].isin(selected_itemid)]
item_features_500 = item_features_500[item_features_500['ItemID'].isin(selected_itemid)]

original_item_id = item_features.ItemID.unique()
new_item_id = list(range(original_item_id.shape[0]))
mapped_item_id = dict(zip(original_item_id, new_item_id))

original_user_id = user_item_interactions.UserID.unique()
new_user_id = list(range(original_user_id.shape[0]))
mapped_user_id = dict(zip(original_user_id, new_user_id))

user_item_interactions.loc[:, 'UserID'] = user_item_interactions['UserID'].map(mapped_user_id).values
user_item_interactions.loc[:, 'ItemID'] = user_item_interactions['ItemID'].map(mapped_item_id).values
item_features.loc[:, 'ItemID'] = item_features['ItemID'].map(mapped_item_id).values
item_features_500.loc[:, 'ItemID'] = item_features_500['ItemID'].map(mapped_item_id).values

trainset, testset = train_test_split(user_item_interactions, test_size=0.2, random_state=20)
trainset = trainset.sort_values(by=['UserID', 'ItemID'])
testset = testset.sort_values(by=['UserID', 'ItemID'])

testset.to_csv('dataset/TestURM_500.csv', index = False)
print("testset Unique ItemID number:",len(testset['ItemID'].unique()))
print("testset Max ItemID:",testset['ItemID'].max())
trainset.to_csv('dataset/TrainURM_500.csv', index = False)
print("trainset Unique ItemID number:",len(trainset['ItemID'].unique()))
print("trainset Max ItemID:",trainset['ItemID'].max())
# item_features.to_csv('dataset/NEW_150_ICM.csv',index = False)
# print("item_features_150 Unique ItemID number:",len(item_features['ItemID'].unique()))
# print("item_features_150 Max ItemID:",item_features['ItemID'].max())
item_features_500.to_csv('dataset/NEW_500_ICM.csv',index = False)
print("item_features_500 Unique ItemID number:",len(item_features_500['ItemID'].unique()))
print("item_features_500 Max ItemID:",item_features_500['ItemID'].max())


