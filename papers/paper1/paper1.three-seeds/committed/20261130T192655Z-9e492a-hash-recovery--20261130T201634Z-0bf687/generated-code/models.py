import torch
from torch import nn
from torch.nn import functional as F

class Forecast(nn.Module):
    def __init__(self, name, lookback, horizon):
        super().__init__()
        if name not in ('Linear', 'NLinear', 'DLinear'):
            raise ValueError(name)
        self.name = name
        self.first = nn.Linear(lookback, horizon, bias=False)
        if name == 'DLinear':
            self.second = nn.Linear(lookback, horizon, bias=False)
    def forward(self, x):
        x = x.transpose(1, 2)
        if self.name == 'NLinear':
            last = x[:, :, -1:]
            y = self.first(x - last) + last
        elif self.name == 'DLinear':
            trend = F.avg_pool1d(F.pad(x, (12, 12), mode='replicate'), 25, stride=1)
            y = self.first(x - trend) + self.second(trend)
        else:
            y = self.first(x)
        return y.transpose(1, 2)
