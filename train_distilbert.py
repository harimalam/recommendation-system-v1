import torch
from torch.utils.data import DataLoader, TensorDataset
import torch.optim as optim
from transformers import DistilBertForSequenceClassification
from tqdm import tqdm
import time
import os

# Setup Device
device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
print(f"BERT Training on: {device}")

# Load Data
print("Loading tensors from disk...")
data = torch.load('data/bert_train_tensors.pt', weights_only=False)
dataset = TensorDataset(data['input_ids'], data['attention_mask'], data['labels'])

# Create DataLoader
loader = DataLoader(dataset, batch_size=16, shuffle=True)

# Define the Model
print("Downloading/Loading pre-trained DistilBERT...")
model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=1).to(device)
optimizer = optim.AdamW(model.parameters(), lr=5e-5)

print(f"Starting Fine-tuning (Total Batches: {len(loader)})")
start_time = time.time()

for epoch in range(3):
    model.train()
    total_loss = 0
    
    # Progress bar for the batches
    pbar = tqdm(loader, desc=f"Epoch {epoch+1}/3", unit="batch")
    
    for batch_idx, batch in enumerate(pbar):
        optimizer.zero_grad()
        
        # Move batch to M2 GPU (MPS)
        input_ids, mask, labels = [t.to(device) for t in batch]
        
        # Forward Pass
        outputs = model(input_ids, attention_mask=mask, labels=labels.unsqueeze(1))
        loss = outputs.loss
        
        # Backward Pass
        loss.backward()
        optimizer.step()
        
        current_loss = loss.item()
        total_loss += current_loss
        
        # Update progress bar suffix with current loss every batch
        if batch_idx % 5 == 0:
            pbar.set_postfix({"loss": f"{current_loss:.4f}"})
    
    avg_loss = total_loss / len(loader)
    print(f"Epoch {epoch+1} Complete | Average Loss: {avg_loss:.4f}")

print(f"\nBERT Training Complete in {time.time() - start_time:.2f}s")
os.makedirs('models', exist_ok=True)
torch.save(model.state_dict(), 'models/distilbert_model.pth')
print("Model saved to models/distilbert_model.pth")