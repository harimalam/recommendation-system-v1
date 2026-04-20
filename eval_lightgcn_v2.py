import torch
import pandas as pd
import numpy as np
import time
import json
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from train_lightgcn_v2 import LightGCN_V2 # Ensure this matches your V2 filename
import os

# --- 1. Metric Calculation Engine ---
def calculate_metrics(y_true, y_pred, duration, k=10):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Error Based
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1e-9))) * 100
    
    # Ranking Based (Relevant if Score >= 4)
    y_true_bin = (y_true >= 4).astype(int)
    order = np.argsort(y_pred)[::-1]
    y_true_sorted = y_true_bin[order]
    
    hr_k = 1 if np.sum(y_true_sorted[:k]) > 0 else 0
    total_rel = np.sum(y_true_bin)
    recall_k = np.sum(y_true_sorted[:k]) / total_rel if total_rel > 0 else 0
    
    prec_k = np.sum(y_true_sorted[:k]) / k
    f1_k = (2 * prec_k * recall_k) / (prec_k + recall_k) if (prec_k + recall_k) > 0 else 0
    
    dcg = np.sum([rel / np.log2(idx + 2) for idx, rel in enumerate(y_true_sorted[:k])])
    idcg = np.sum([1 / np.log2(idx + 2) for idx in range(min(int(total_rel), k))])
    ndcg_k = dcg / idcg if idcg > 0 else 0

    return {
        'MAE': mae, 'MSE': mse, 'RMSE': rmse, 'R2': r2, 'MAPE': mape, 'Time': duration,
        'Recall': recall_k, 'F1': f1_k, 'HR@k': hr_k, 'NDCG': ndcg_k
    }

# --- 2. Setup and Inference ---
device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
print(f"📊 Evaluating LightGCN V2 on: {device}")

with open('data/metadata.json', 'r') as f: meta = json.load(f)
test_df = pd.read_csv('data/test_data.csv', encoding='latin1').head(2000)

# Initialize V2 Model and Load V2 Weights
model = LightGCN_V2(meta['num_users'], meta['num_items']).to(device)
model.load_state_dict(torch.load('models/lightgcn_model_v2.pth'))
model.eval()

u = torch.tensor(test_df['user_idx'].values).to(device)
i = torch.tensor(test_df['item_idx'].values).to(device)
y_true = test_df['Score'].values

t0 = time.time()
with torch.no_grad():
    y_pred = model(u, i).cpu().numpy()
duration = time.time() - t0

stats = calculate_metrics(y_true, y_pred, duration)

# --- 3. Save Text Report ---
os.makedirs('results', exist_ok=True)
report_path = 'results/lightgcn_evaluation_report.txt' # Overwriting the old one for the final comparison

with open(report_path, 'w') as f:
    f.write("=== LightGCN V2 (Calibrated) Evaluation Report ===\n")
    f.write(f"Timestamp: {time.ctime()}\n")
    f.write("-" * 45 + "\n")
    for k, v in stats.items():
        f.write(f"{k:<15} | {v:.6f}\n")
    f.write("-" * 45 + "\n")

print(f"📄 V2 Report saved to: {report_path}")

# --- 4. Plotting ---
plt.style.use('ggplot')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
ax1.bar(['MAE', 'RMSE', 'R2'], [stats['MAE'], stats['RMSE'], stats['R2']], color='#f1c40f')
ax1.set_title('Error Metrics (V2)')
ax2.bar(['Recall', 'NDCG'], [stats['Recall'], stats['NDCG']], color='#f39c12')
ax2.set_title('Ranking Metrics (V2)')
plt.savefig('results/lightgcn_v2_plots.png')
print(f"🖼️ V2 Plots saved to: results/lightgcn_v2_plots.png")
plt.show()