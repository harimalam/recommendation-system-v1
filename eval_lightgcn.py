import torch
import pandas as pd
import numpy as np
import time
import json
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from train_lightgcn import LightGCN  # Import your LightGCN architecture
import os

# --- Metric Calculation Engine ---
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

# --- Setup and Inference ---
device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
print(f"Starting LightGCN Evaluation on: {device}")

# Load Meta and Test Data
with open('data/metadata.json', 'r') as f: meta = json.load(f)
test_df = pd.read_csv('data/test_data.csv', encoding='latin1').head(2000)

# Initialize Model and Load Weights
model = LightGCN(meta['num_users'], meta['num_items']).to(device)
model.load_state_dict(torch.load('models/lightgcn_model.pth'))
model.eval()

# Prepare Tensors
u = torch.tensor(test_df['user_idx'].values).to(device)
i = torch.tensor(test_df['item_idx'].values).to(device)
y_true = test_df['Score'].values

# Run Inference
t0 = time.time()
with torch.no_grad():
    y_pred = model(u, i).cpu().numpy()
duration = time.time() - t0

stats = calculate_metrics(y_true, y_pred, duration)

# --- Save Text Report ---
os.makedirs('results', exist_ok=True)
report_path = 'results/lightgcn_evaluation_report.txt'

with open(report_path, 'w') as f:
    f.write("=== LightGCN (Graph-Based) Evaluation Report ===\n")
    f.write(f"Timestamp: {time.ctime()}\n")
    f.write("-" * 45 + "\n")
    f.write(f"{'Parameter':<15} | {'Value':<15}\n")
    f.write("-" * 45 + "\n")
    for k, v in stats.items():
        f.write(f"{k:<15} | {v:.6f}\n")
    f.write("-" * 45 + "\n")

print(f"Text report saved to: {report_path}")

# --- Save Visualization ---
plt.style.use('ggplot')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# Error Chart
error_keys = ['MAE', 'RMSE', 'R2']
ax1.bar(error_keys, [stats[k] for k in error_keys], color='#f1c40f') # Yellow for LightGCN
ax1.set_title('Error-Based Parameters (Lower is Better*)')
ax1.set_ylim(0, max([stats[k] for k in error_keys]) + 0.5)

# Ranking Chart
rank_keys = ['Recall', 'F1', 'HR@k', 'NDCG']
ax2.bar(rank_keys, [stats[k] for k in rank_keys], color='#f39c12') # Orange for LightGCN
ax2.set_title('Ranking-Based Parameters (Higher is Better)')
ax2.set_ylim(0, 1.1)

plt.suptitle(f"LightGCN Model Performance (Inference Time: {duration:.4f}s)", fontsize=16)
plot_path = 'results/lightgcn_evaluation_plots.png'
plt.savefig(plot_path)
print(f"Plots saved to: {plot_path}")
plt.show()