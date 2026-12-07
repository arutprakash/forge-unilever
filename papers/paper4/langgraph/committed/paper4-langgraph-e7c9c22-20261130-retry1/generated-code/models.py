import math
import torch
from torch import nn

class TimeBase(nn.Module):
    def __init__(self, lookback, horizon, period=24, rank=6):
        super().__init__()
        self.lookback, self.horizon, self.period = lookback, horizon, period
        self.n = math.ceil(lookback / period)
        self.out_n = math.ceil(horizon / period)
        self.extract = nn.Linear(self.n, rank)
        self.forecast = nn.Linear(rank, self.out_n)

    def forward(self, x):
        # [batch,time,channel] -> [batch,channel,segment,position]
        z = x.transpose(1, 2)
        pad = self.n * self.period - self.lookback
        if pad:
            # Complete the last segment with the immediately preceding values.
            z = torch.cat((z, z[..., -self.period:-self.period + pad]), dim=-1)
        z = z.reshape(x.shape[0], x.shape[2], self.n, self.period)
        basis = self.extract(z.transpose(-1, -2)).transpose(-1, -2)
        out = self.forecast(basis.transpose(-1, -2)).transpose(-1, -2)
        return out.reshape(x.shape[0], x.shape[2], -1)[..., :self.horizon].transpose(1, 2), basis

def orthogonal_loss(basis):
    # Eq. (5)-(6), literally X_basis^T X_basis; average over samples/channels.
    gram = basis.transpose(-1, -2) @ basis
    off = gram - torch.diag_embed(torch.diagonal(gram, dim1=-2, dim2=-1))
    return off.square().sum(dim=(-1, -2)).mean()
