import os
import sys
import copy
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from ml.model import RealEstateGNN

torch.manual_seed(42)
data = torch.load('data/dataset.pt', weights_only=False)
print("X shape:", data.x.shape)

g = torch.Generator().manual_seed(42)
perm = torch.randperm(data.x.size(0), generator=g)
test_idx = perm[:12]
train_idx = perm[12:]

train_mask = torch.zeros(data.x.size(0), dtype=torch.bool)
test_mask = torch.zeros(data.x.size(0), dtype=torch.bool)
train_mask[train_idx] = True
test_mask[test_idx] = True
print(f"Train: {train_idx.numel()}, Test: {test_idx.numel()}")

# Нормализация по TRAIN, чтобы не было утечки из теста
x_mean = data.x[train_mask].mean(dim=0, keepdim=True)
x_std = data.x[train_mask].std(dim=0, keepdim=True) + 1e-6
x_norm = (data.x - x_mean) / x_std

y_mean = data.y[train_mask].mean()
y_std = data.y[train_mask].std() + 1e-6
y_norm = (data.y - y_mean) / y_std

model = RealEstateGNN(in_channels=data.x.shape[1], hidden_channels=32, out_channels=1)
optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
criterion = nn.MSELoss()

best_test_loss = float('inf')
best_state = None
patience_counter = 0
best_epoch = -1
patience = 80

print("--- Старт обучения ---")
for epoch in range(501):
    model.train()
    optimizer.zero_grad()
    out = model(x_norm, data.edge_index)
    loss = criterion(out[train_mask], y_norm[train_mask])
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    model.eval()
    with torch.no_grad():
        test_loss = criterion(model(x_norm, data.edge_index)[test_mask], y_norm[test_mask]).item()

    if test_loss < best_test_loss - 1e-4:
        best_test_loss = test_loss
        best_state = copy.deepcopy(model.state_dict())
        patience_counter = 0
        best_epoch = epoch
    else:
        patience_counter += 1

    if epoch % 20 == 0:
        print(f"epoch {epoch} | train_loss {loss.item():.4f} | test_loss {test_loss:.4f}")

    if patience_counter >= patience:
        print(f"Early stopping на эпохе {epoch}, лучшая эпоха: {best_epoch}")
        break

model.load_state_dict(best_state)
model.eval()

with torch.no_grad():
    preds = model(x_norm, data.edge_index) * y_std + y_mean
    actuals = data.y
    for name, mask in [("TRAIN", train_mask), ("TEST", test_mask)]:
        p = preds[mask].detach().cpu().numpy().flatten()
        a = actuals[mask].detach().cpu().numpy().flatten()
        mae = mean_absolute_error(a, p)
        rmse = mean_squared_error(a, p) ** 0.5
        r2 = r2_score(a, p)
        print(f"{name}: MAE: {mae:.2f} | RMSE: {rmse:.2f} | R2: {r2:.3f}")
        print(f"  Предсказания: {[round(float(v), 1) for v in p[:6]]} ...")
        print(f"  Реальные:      {[round(float(v), 1) for v in a[:6]]} ...")

torch.save(model.state_dict(), 'ml/gnn_model.pth')
torch.save({'x_mean': x_mean, 'x_std': x_std, 'y_mean': y_mean, 'y_std': y_std}, 'ml/scaler.pt')
print("[+] модель сохранена: ml/gnn_model.pth")