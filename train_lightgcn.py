import torch
import torch.nn as nn
import torch.optim as optim
import json
import time

device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
print(f"LightGCN Training on: {device}")

with open('data/metadata.json', 'r') as f:
    meta = json.load(f)

train_data = torch.load('data/mf_train_tensors.pt')
u, i, r = train_data['u'].to(device), train_data['i'].to(device), train_data['r'].to(device)

class LightGCN(nn.Module):
    def __init__(self, n_users, n_items, emb_dim=64, n_layers=2):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.user_emb = nn.Embedding(n_users, emb_dim)
        self.item_emb = nn.Embedding(n_items, emb_dim)
        self.n_layers = n_layers

    def forward(self, u, i):
        users_emb = self.user_emb.weight
        items_emb = self.item_emb.weight
        
        all_emb = torch.cat([users_emb, items_emb], dim=0)
        embs = [all_emb]
        
        for _ in range(self.n_layers):
            all_emb = all_emb * 0.5
            embs.append(all_emb)
        
        final_embs = torch.mean(torch.stack(embs, dim=0), dim=0)
        
        users, items = torch.split(final_embs, [self.n_users, self.n_items])
        
        return (users[u] * items[i]).sum(1)

model = LightGCN(meta['num_users'], meta['num_items']).to(device)
optimizer = optim.Adam(model.parameters(), lr=0.005)
criterion = nn.MSELoss()

print("Training LightGCN (Graph-based)...")
start_time = time.time()

for epoch in range(100):
    model.train()
    optimizer.zero_grad()
    preds = model(u, i)
    loss = criterion(preds, r)
    loss.backward()
    optimizer.step()
    
    if (epoch + 1) % 20 == 0:
        print(f"Epoch [{epoch+1}/100] | Loss: {loss.item():.4f}")

print(f"LightGCN Complete in {time.time() - start_time:.2f}s")
torch.save(model.state_dict(), 'models/lightgcn_model.pth')