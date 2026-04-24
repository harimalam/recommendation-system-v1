import torch
import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, confusion_matrix
from transformers import DistilBertForSequenceClassification, DistilBertTokenizer
import os

# =========================
# 📊 METRICS
# =========================
def calculate_metrics(y_true, y_pred, duration, k=10):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # --- Regression Metrics ---
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1e-9))) * 100

    # --- Ranking Metrics (Improved) ---
    threshold = np.percentile(y_true, 80)
    y_true_bin = (y_true >= threshold).astype(int)

    order = np.argsort(y_pred)[::-1]
    y_true_sorted = y_true_bin[order]

    total_rel = np.sum(y_true_bin)

    hr_k = 1 if np.sum(y_true_sorted[:k]) > 0 else 0
    recall_k = np.sum(y_true_sorted[:k]) / total_rel if total_rel > 0 else 0
    precision_k = np.sum(y_true_sorted[:k]) / k

    f1_k = (2 * precision_k * recall_k) / (precision_k + recall_k) if (precision_k + recall_k) > 0 else 0

    dcg = np.sum([rel / np.log2(i + 2) for i, rel in enumerate(y_true_sorted[:k])])
    idcg = np.sum([1 / np.log2(i + 2) for i in range(min(int(total_rel), k))])
    ndcg_k = dcg / idcg if idcg > 0 else 0

    return {
        'MAE': mae, 'MSE': mse, 'RMSE': rmse, 'R2': r2, 'MAPE': mape, 'Time': duration,
        'Precision@K': precision_k, 'Recall@K': recall_k, 'F1@K': f1_k, 'HR@K': hr_k, 'NDCG@K': ndcg_k
    }

# =========================
# ⚙️ SETUP
# =========================
device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
print(f"Running on: {device}")

os.makedirs('results', exist_ok=True)

# =========================
# 📥 LOAD DATA
# =========================
test_df = pd.read_csv('data/test_data.csv', encoding='latin1').head(1000)

y_true = test_df['Score'].values.astype(float)
texts = test_df['Text'].astype(str).tolist()

# =========================
# 🤖 LOAD MODEL (REGRESSION)
# =========================
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

model = DistilBertForSequenceClassification.from_pretrained(
    'distilbert-base-uncased',
    num_labels=1
).to(device)

model.load_state_dict(torch.load('models/distilbert_model.pth', map_location=device))
model.eval()

# =========================
# 🚀 BATCH INFERENCE
# =========================
def batch_inference(texts, batch_size=32):
    preds = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]

        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            batch_preds = outputs.logits.squeeze(-1).cpu().numpy()

        preds.extend(batch_preds)

    return np.array(preds)

t0 = time.time()
y_pred = batch_inference(texts)
duration = time.time() - t0

# =========================
# 📊 METRICS
# =========================
stats = calculate_metrics(y_true, y_pred, duration)

# =========================
# 📝 SAVE REPORT
# =========================
report_path = 'results/bert_evaluation_report.txt'

with open(report_path, 'w') as f:
    f.write("=== DistilBERT Evaluation (Regression) ===\n")
    f.write(f"Time: {time.ctime()}\n")
    f.write("-" * 50 + "\n")

    for k, v in stats.items():
        f.write(f"{k:<15}: {v:.6f}\n")

print(f"Report saved → {report_path}")

# =========================
# 📊 BAR CHARTS
# =========================
plt.style.use('ggplot')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Error Metrics
err_keys = ['MAE', 'RMSE', 'R2']
ax1.bar(err_keys, [stats[k] for k in err_keys])
ax1.set_title("Error Metrics")

# Ranking Metrics
rank_keys = ['Precision@K', 'Recall@K', 'F1@K', 'NDCG@K']
ax2.bar(rank_keys, [stats[k] for k in rank_keys])
ax2.set_title("Ranking Metrics")

plt.suptitle(f"DistilBERT Performance (Time: {duration:.2f}s)")
plt.savefig('results/bar_charts.png')
plt.close()

# =========================
# 🔥 HEATMAPS
# =========================

# --- 1. Correlation Heatmap ---
df_corr = pd.DataFrame({'y_true': y_true, 'y_pred': y_pred})

plt.figure(figsize=(5, 4))
sns.heatmap(df_corr.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation")
plt.savefig('results/heatmap_corr.png')
plt.close()

# --- 2. Error Distribution Heatmap (Binned - FIXED) ---
errors = y_true - y_pred

hist, xedges, yedges = np.histogram2d(y_true, y_pred, bins=20)

plt.figure(figsize=(6, 5))
sns.heatmap(hist, cmap='coolwarm')
plt.title("Error Density Heatmap")
plt.xlabel("Predicted bins")
plt.ylabel("True bins")
plt.savefig('results/heatmap_error_density.png')
plt.close()

# --- 3. Confusion Matrix (Rounded for Visualization) ---
y_true_cls = np.clip(np.round(y_true), 1, 5).astype(int)
y_pred_cls = np.clip(np.round(y_pred), 1, 5).astype(int)

cm = confusion_matrix(y_true_cls, y_pred_cls)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix (Approx)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig('results/heatmap_confusion.png')
plt.close()

print("All results saved in /results ✅")