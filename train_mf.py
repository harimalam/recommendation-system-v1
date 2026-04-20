import torch
import torch.nn as nn
import torch.optim as optim
import time
import json

# Setup Device
device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
print(f"Training on: {device}")

# Load Metadata
with open('data/metadata.json', 'r') as f:
    meta = json.load(f)

# Load Data
train_data = torch.load('data/mf_train_tensors.pt')
u, i, r = train_data['u'].to(device), train_data['i'].to(device), train_data['r'].to(device)


# Define the Model
class MFModel(nn.Module):
    def __init__(self, n_users, n_items, emb_dim=64):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, emb_dim)
        self.item_emb = nn.Embedding(n_items, emb_dim)
        self.flatten = nn.Flatten()

    def forward(self, u, i):
        dot = (self.user_emb(u) * self.item_emb(i)).sum(1)
        return dot

model = MFModel(meta['num_users'], meta['num_items']).to(device)
optimizer = optim.Adam(model.parameters(), lr=0.01)
criterion = nn.MSELoss()

# Train the Model
print("Starting Matrix Factorization Training...")
start_time = time.time()

for epoch in range(100):
    # Train MF Model
    model.train()

    # Zero gradients (prevent gradient accumulation)
    optimizer.zero_grad()

    # Forward pass (get predictions)
    preds = model(u, i)

    # Calculate loss (compare predictions to actual ratings)
    loss = criterion(preds, r)

    # Backward pass (calculate gradients)
    loss.backward()

    # Update weights (adjust model parameters)
    optimizer.step()

    # Print progress every 20 epochs
    if (epoch + 1) % 20 == 0:
        print(f"Epoch [{epoch+1}/100] | Loss: {loss.item():.4f}")

train_time = time.time() - start_time
print(f"Training Complete in {train_time:.2f}s")

# Save the trained model
torch.save(model.state_dict(), 'models/mf_model.pth')
print("Model saved to models/mf_model.pth")