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
        # x: batch, time, channels; shared weights across all channels.
        b, t, c = x.shape
        x = x.transpose(1, 2)
        pad = self.n * self.period - t
        if pad:
            # Complete final segment using the matching tail of the preceding segment.
            x = torch.cat((x, x[..., -self.period:-self.period + pad]), dim=-1)
        x = x.reshape(b, c, self.n, self.period).transpose(-1, -2)
        basis = self.extract(x).transpose(-1, -2)  # B,C,R,P
        pred = self.forecast(basis.transpose(-1, -2)).transpose(-1, -2)
        return pred.reshape(b, c, -1)[..., :self.horizon].transpose(1, 2), basis

def orthogonal_loss(basis):
    # Equation (5) literally gives P x P Gram, despite its component-orthogonality wording.
    gram = basis.transpose(-1, -2) @ basis
    off = gram - torch.diag_embed(torch.diagonal(gram, dim1=-2, dim2=-1))
    return off.square().sum(dim=(-1, -2)).mean()
