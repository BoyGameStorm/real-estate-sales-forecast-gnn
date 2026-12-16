import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv

class RealEstateGNN(torch.nn.Module):
    def __init__(self, in_channels: int, hidden: int = 32):
        super().__init__()
        self.gat1 = GATConv(in_channels, hidden, heads=4, concat=True)
        self.gat2 = GATConv(hidden * 4, hidden, heads=1, concat=False)
        self.fc = torch.nn.Linear(hidden, 1)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.gat1(x, edge_index)
        x = F.elu(x)
        x = self.gat2(x, edge_index)
        x = F.elu(x)
        return self.fc(x)