import torch
from torch import nn
import torch.nn.functional as F

class Forecast(nn.Module):
    def __init__(self, name, lookback, horizon):
        super().__init__()
        self.name = name
        if name not in ('Linear', 'NLinear', 'DLinear'):
            raise ValueError(name)
        self.linear = nn.Linear(lookback, horizon, bias=False)
        if name == 'DLinear':
            self.trend = nn.Linear(lookback, horizon, bias=False)

    def forward(self, x):
        x = x.transpose(1, 2)
        if self.name == 'NLinear':
            last = x[:, :, -1:]
            y = self.linear(x - last) + last
        elif self.name == 'DLinear':
            trend = F.avg_pool1d(F.pad(x, (12, 12), mode='replicate'), 25, stride=1)
            y = self.linear(x - trend) + self.trend(trend)
        else:
            y = self.linear(x)
        return y.transpose(1, 2)
