import torch
from torch import nn
from torch.nn import functional as F

class ForecastModel(nn.Module):
    def __init__(self, name, lookback, horizon):
        super().__init__()
        if name not in ('Linear', 'NLinear', 'DLinear'):
            raise ValueError('unknown model')
        self.name = name
        if name == 'DLinear':
            self.seasonal = nn.Linear(lookback, horizon)
            self.trend = nn.Linear(lookback, horizon)
        else:
            self.linear = nn.Linear(lookback, horizon)

    def forward(self, x):
        # Input [batch, time, channels]; linear maps act on time only.
        if self.name == 'NLinear':
            last = x[:, -1:, :]
            return self.linear((x - last).transpose(1, 2)).transpose(1, 2) + last
        if self.name == 'DLinear':
            t = x.transpose(1, 2)
            trend = F.avg_pool1d(F.pad(t, (12, 12), mode='replicate'), 25, stride=1)
            return (self.seasonal(t - trend) + self.trend(trend)).transpose(1, 2)
        return self.linear(x.transpose(1, 2)).transpose(1, 2)
