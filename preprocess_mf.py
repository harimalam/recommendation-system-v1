import pandas as pd
import torch
import os

def prepare_mf_data():
    print("Creating Tensors for MF/LightGCN...")
    train = pd.read_csv('data/train_data.csv')
    test = pd.read_csv('data/test_data.csv')

    train_data = {
        'u': torch.LongTensor(train['user_idx'].values),
        'i': torch.LongTensor(train['item_idx'].values),
        'r': torch.FloatTensor(train['Score'].values)
    }

    test_data = {
        'u': torch.LongTensor(test['user_idx'].values),
        'i': torch.LongTensor(test['item_idx'].values),
        'r': torch.FloatTensor(test['Score'].values)
    }

    torch.save(train_data, 'data/mf_train_tensors.pt')
    torch.save(test_data, 'data/mf_test_tensors.pt')
    print("MF Tensors saved to data/ folder.")

if __name__ == "__main__":
    prepare_mf_data()