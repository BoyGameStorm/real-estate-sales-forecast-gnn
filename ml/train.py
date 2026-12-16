import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from ml.model import RealEstateGNN

def train():
    data = torch.load("data/dataset.pt", weights_only=False)
    model = RealEstateGNN(in_channels=data.x.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = torch.nn.MSELoss()

    model.train()
    for epoch in range(200):
        opt.zero_grad()
        out = model(data)
        loss = loss_fn(out, data.y)
        loss.backward()
        opt.step()
        if epoch % 50 == 0:
            print(f"epoch {epoch:3d} | loss {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        pred = model(data).squeeze()
        mae = torch.mean(torch.abs(pred - data.y.squeeze())).item()
        rmse = torch.sqrt(torch.mean((pred - data.y.squeeze()) ** 2)).item()
    print(f"[+] MAE: {mae:.2f} | RMSE: {rmse:.2f}")

    torch.save(model.state_dict(), "ml/gnn_model.pth")
    print("[+] модель сохранена: ml/gnn_model.pth")

if __name__ == "__main__":
    train()