import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

class RealEstateGNN(nn.Module):
    def __init__(self, in_channels=6, hidden_channels=32, out_channels=1):
        super().__init__()
        self.input_proj = nn.Linear(in_channels, hidden_channels)
        self.conv1 = SAGEConv(hidden_channels, hidden_channels)
        self.fc1 = nn.Linear(hidden_channels, 16)
        self.fc2 = nn.Linear(16, out_channels)

    def forward(self, x, edge_index):
        h0 = F.relu(self.input_proj(x))
        h1 = F.relu(self.conv1(h0, edge_index))
        h = h0 + h1  # residual от oversmoothing
        h = F.relu(self.fc1(h))
        h = F.dropout(h, p=0.1, training=self.training)
        return self.fc2(h)