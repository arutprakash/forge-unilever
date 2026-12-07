import torch
from torch import nn


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.MultiheadAttention(256, 4, dropout=0.1, batch_first=True)
        self.norm1 = nn.LayerNorm(256)
        self.norm2 = nn.LayerNorm(256)
        self.ff = nn.Sequential(nn.Linear(256, 1024), nn.GELU(), nn.Dropout(0.1), nn.Linear(1024, 256))
        self.dropout1 = nn.Dropout(0.1)
        self.dropout2 = nn.Dropout(0.1)

    def forward(self, x):
        a = self.attention(x, x, x, need_weights=False)[0]
        x = self.norm1(x + self.dropout1(a))
        return self.norm2(x + self.dropout2(self.ff(x)))


class ITransformer(nn.Module):
    def __init__(self, lookback=96, horizon=96):
        super().__init__()
        self.embedding = nn.Linear(lookback, 256)
        self.blocks = nn.ModuleList([Block() for _ in range(2)])
        self.projection = nn.Linear(256, horizon)

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        scale = torch.sqrt(x.var(dim=1, unbiased=False, keepdim=True) + 1e-5)
        x = ((x - mean) / scale).transpose(1, 2)
        x = self.embedding(x)
        for block in self.blocks:
            x = block(x)
        return self.projection(x).transpose(1, 2) * scale + mean
