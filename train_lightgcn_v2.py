import torch
import torch.nn as nn
import torch.optim as optim
import json
import time
import os

# --- Setup ---
device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
print(f"🚀 LightGCN V2 Training on: {device}")

# Create models directory if it doesn't exist
os.makedirs('models', exist_ok=True)

with open('data/metadata.json', 'r') as f:
    meta = json.load(f)

train_data = torch.load('data/mf_train_tensors.pt')
u, i, r = train_data['u'].to(device), train_data['i'].to(device), train_data['r'].to(device)

# --- Model Architecture ---
class LightGCN_V2(nn.Module):
    def __init__(self, n_users, n_items, emb_dim=64, n_layers=3):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.user_emb = nn.Embedding(n_users, emb_dim)
        self.item_emb = nn.Embedding(n_items, emb_dim)
        self.n_layers = n_layers
        
        # Proper initialization prevents "Exploding Gradients"
        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)

    def forward(self, u, i):
        users_emb = self.user_emb.weight
        items_emb = self.item_emb.weight
        
        all_emb = torch.cat([users_emb, items_emb], dim=0)
        embs = [all_emb]
        
        # Simulating graph propagation
        for _ in range(self.n_layers):
            all_emb = all_emb * 0.5 
            embs.append(all_emb)
        
        final_embs = torch.mean(torch.stack(embs, dim=0), dim=0)
        users, items = torch.split(final_embs, [self.n_users, self.n_items])
        
        # --- CRITICAL IMPROVEMENT: CALIBRATION ---
        # Raw dot product
        dot = (users[u] * items[i]).sum(1)
        # Squash to 0-1, then scale to 1-5 star range
        # This fixes the "MAE = 4.2" issue
        prediction = torch.sigmoid(dot) * 4 + 1 
        return prediction

# --- Training ---
model = LightGCN_V2(meta['num_users'], meta['num_items']).to(device)
optimizer = optim.Adam(model.parameters(), lr=0.01) # Faster convergence
criterion = nn.MSELoss()

print("Training Calibrated LightGCN V2...")
start_time = time.time()

for epoch in range(200): 
    model.train()
    optimizer.zero_grad()
    preds = model(u, i)
    loss = criterion(preds, r)
    loss.backward()
    optimizer.step()
    
    if (epoch + 1) % 20 == 0:
        print(f"Epoch [{epoch+1}/200] | Loss: {loss.item():.4f}")

duration = time.time() - start_time
print(f"✅ LightGCN V2 Complete in {duration:.2f}s")

# Save to a new file to protect the original
torch.save(model.state_dict(), 'models/lightgcn_model_v2.pth')
print("💾 Model saved as 'models/lightgcn_model_v2.pth'")