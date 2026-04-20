import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

# --- 1. Parsing Engine ---
def parse_report(file_path):
    data = {}
    if not os.path.exists(file_path): return None
    with open(file_path, 'r') as f:
        for line in f:
            if '|' in line and 'Parameter' not in line and '---' not in line:
                parts = line.split('|')
                data[parts[0].strip()] = float(parts[1].strip())
    return data

# --- 2. Load Data ---
results_dir = 'results'
models = ['MF', 'LightGCN', 'DistilBERT']
mf_data = parse_report(f'{results_dir}/mf_evaluation_report.txt')
lgcn_data = parse_report(f'{results_dir}/lightgcn_evaluation_report.txt')
bert_data = parse_report(f'{results_dir}/bert_evaluation_report.txt')

df = pd.DataFrame([mf_data, lgcn_data, bert_data], index=models)

# --- 3. Visualization: The 10-Panel Deep Dive ---
plt.style.use('ggplot')
fig, axes = plt.subplots(2, 5, figsize=(25, 10)) # 2 rows, 5 columns for all 10 metrics
colors = ['#3498db', '#f1c40f', '#2ecc71'] # MF (Blue), LGCN (Yellow), BERT (Green)

# List of metrics in your specific order
error_metrics = ['MAE', 'MSE', 'RMSE', 'R2', 'MAPE']
ranking_metrics = ['Recall', 'F1', 'HR@k', 'NDCG', 'Time']

# Plot Row 1: Error Based
for idx, metric in enumerate(error_metrics):
    df[metric].plot(kind='bar', ax=axes[0, idx], color=colors)
    axes[0, idx].set_title(f'{metric}', fontweight='bold', fontsize=14)
    axes[0, idx].tick_params(axis='x', rotation=0)

# Plot Row 2: Ranking Based & Time
for idx, metric in enumerate(ranking_metrics):
    df[metric].plot(kind='bar', ax=axes[1, idx], color=colors)
    axes[1, idx].set_title(f'{metric}', fontweight='bold', fontsize=14)
    axes[1, idx].tick_params(axis='x', rotation=0)
    if metric == 'Time':
        axes[1, idx].set_yscale('log')
        axes[1, idx].set_ylabel('Seconds (Log Scale)')

plt.suptitle('Complete Performance Evaluation: 10 Parameter Comparison', fontsize=24, y=1.02)
plt.tight_layout()
plt.savefig('results/master_10_parameter_comparison.png', dpi=300)
plt.show()

# Print the full dataframe for your records
print("\n" + "="*100)
print(df.to_string())
print("="*100)