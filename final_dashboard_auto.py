import torch
import pandas as pd
import numpy as np
import time
import json
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from transformers import DistilBertForSequenceClassification, DistilBertTokenizer
import os

# --- Metric Calculation Helper ---
def calculate_all_metrics(y_true, y_pred, duration, k=10):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Error Metrics
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    
    # Ranking Metrics (Treat 4-5 stars as 'Relevant')
    y_true_bin = (y_true >= 4).astype(int)
    order = np.argsort(y_pred)[::-1]
    y_true_sorted = y_true_bin[order]
    
    recall_k = np.sum(y_true_sorted[:k]) / np.sum(y_true_bin) if np.sum(y_true_bin) > 0 else 0
    
    # NDCG@k
    dcg = np.sum([rel / np.log2(idx + 2) for idx, rel in enumerate(y_true_sorted[:k])])
    idcg = np.sum([1 / np.log2(idx + 2) for idx in range(min(int(np.sum(y_true_bin)), k))])
    ndcg_k = dcg / idcg if idcg > 0 else 0

    return {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'Recall': recall_k, 'NDCG': ndcg_k, 'Time': duration}

# --- Setup ---
device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
print(f"Starting Evaluation on: {device}")

with open('data/metadata.json', 'r') as f: meta = json.load(f)
test_df = pd.read_csv('data/test_data.csv', encoding='latin1').head(1000) # Using 1000 for balanced speed/accuracy
y_test = test_df['Score'].values
model_stats = {}

# --- Evaluate Matrix Factorization ---
from train_mf import MFModel
print("Evaluating MF...")
mf = MFModel(meta['num_users'], meta['num_items']).to(device)
mf.load_state_dict(torch.load('models/mf_model.pth'))
mf.eval()
t0 = time.time()
with torch.no_grad():
    u, i = torch.tensor(test_df['user_idx'].values).to(device), torch.tensor(test_df['item_idx'].values).to(device)
    preds = mf(u, i).cpu().numpy()
model_stats['MF'] = calculate_all_metrics(y_test, preds, time.time()-t0)

# --- Evaluate LightGCN ---
from train_lightgcn import LightGCN
print("Evaluating LightGCN...")
lgcn = LightGCN(meta['num_users'], meta['num_items']).to(device)
lgcn.load_state_dict(torch.load('models/lightgcn_model.pth'))
lgcn.eval()
t0 = time.time()
with torch.no_grad():
    preds = lgcn(u, i).cpu().numpy()
model_stats['LightGCN'] = calculate_all_metrics(y_test, preds, time.time()-t0)

# --- Evaluate DistilBERT ---
print("Evaluating DistilBERT...")
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
bert = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=1).to(device)
bert.load_state_dict(torch.load('models/distilbert_model.pth'))
bert.eval()
texts = test_df['Text'].astype(str).tolist()
inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
t0 = time.time()
with torch.no_grad():
    preds = bert(**inputs).logits.squeeze().cpu().numpy()
model_stats['DistilBERT'] = calculate_all_metrics(y_test, preds, time.time()-t0)

# --- 6. Visualization ---
df_viz = pd.DataFrame(model_stats).T
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

df_viz[['MAE', 'RMSE']].plot(kind='bar', ax=axes[0], color=['#3498db', '#2980b9'])
axes[0].set_title('Error (Lower is Better)')

df_viz[['Recall', 'NDCG']].plot(kind='bar', ax=axes[1], color=['#2ecc71', '#27ae60'])
axes[1].set_title('Ranking (Higher is Better)')

df_viz['Time'].plot(kind='bar', ax=axes[2], color='#e74c3c')
axes[2].set_yscale('log')
axes[2].set_title('Inference Time (Log Scale)')

plt.tight_layout()
plt.savefig('final_results.png')
print("\nFinal Dashboard saved as 'final_results.png'")
plt.show()