import torch
from torch import nn
from torch.nn import functional as F

class TemporalMLP(nn.Module):
    def __init__(self, a, hidden, b):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(a, hidden), nn.GELU(), nn.Linear(hidden, b))
    def forward(self, x):
        return self.net(x.transpose(1, 2)).transpose(1, 2)

class PDM(nn.Module):
    def __init__(self, lengths):
        super().__init__()
        self.season = nn.ModuleList([TemporalMLP(lengths[i], lengths[i+1], lengths[i+1]) for i in range(3)])
        self.trend = nn.ModuleList([TemporalMLP(lengths[i+1], lengths[i], lengths[i]) for i in range(3)])
        self.channel = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 16))
    def forward(self, xs):
        trends = [F.avg_pool1d(F.pad(x.transpose(1,2), (12,12), mode='replicate'), 25, stride=1).transpose(1,2) for x in xs]
        seasons = [x-t for x,t in zip(xs,trends)]
        for i in range(3):
            seasons[i+1] = seasons[i+1] + self.season[i](seasons[i])
        for i in range(2,-1,-1):
            trends[i] = trends[i] + self.trend[i](trends[i+1])
        return [x + self.channel(s+t) for x,s,t in zip(xs,seasons,trends)]

class TimeMixer(nn.Module):
    def __init__(self, lookback, horizon, features):
        super().__init__()
        lengths = [lookback // (2**i) for i in range(4)]
        self.embedding = nn.Linear(features, 16)
        self.blocks = nn.ModuleList([PDM(lengths) for _ in range(2)])
        self.temporal = nn.ModuleList([nn.Linear(n,horizon) for n in lengths])
        self.projection = nn.ModuleList([nn.Linear(16,features) for _ in lengths])
    def forward(self, x):
        scales = [x]
        for _ in range(3):
            scales.append(F.avg_pool1d(scales[-1].transpose(1,2), 2, stride=2).transpose(1,2))
        scales = [self.embedding(s) for s in scales]
        for block in self.blocks:
            scales = block(scales)
        return sum(proj(temp(s.transpose(1,2)).transpose(1,2)) for s,temp,proj in zip(scales,self.temporal,self.projection))
