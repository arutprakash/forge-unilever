import math
import torch
from torch import nn

class SimpleTM(nn.Module):
    def __init__(self, lookback=96, horizon=96, channels=7, latent=32, levels=3):
        super().__init__()
        self.channels, self.levels = channels, levels
        self.projection = nn.Linear(lookback, latent)
        self.q = nn.Linear(latent, latent)
        self.k = nn.Linear(latent, latent)
        self.v = nn.Linear(latent, latent)
        a = 1 / math.sqrt(2)
        def filt(coeff):
            return nn.Parameter(torch.tensor(coeff, dtype=torch.float32).repeat(channels, 1))
        self.analysis_low = filt([a, a])
        self.analysis_high = filt([-a, a])
        self.synthesis_low = filt([a, a])
        self.synthesis_high = filt([a, -a])
        self.ff1 = nn.Linear(latent, latent)
        self.ff2 = nn.Linear(latent, horizon)
        self.norm = nn.LayerNorm(horizon)
        i, j = torch.triu_indices(channels, channels, offset=1)
        self.register_buffer('pair_i', i)
        self.register_buffer('pair_j', j)

    @staticmethod
    def filter(x, weights, dilation):
        return x * weights[:, 0][None, :, None] + torch.roll(x, -dilation, -1) * weights[:, 1][None, :, None]

    def attention(self, x):
        q, k, v = (layer(x).transpose(1, 2) for layer in (self.q, self.k, self.v))
        dot = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(self.channels), dim=-1) @ v
        # Contract keys and values first: equivalent to sum_j (q_i ∧ k_j) v_j.
        kv = torch.einsum('btc,btd->bcd', k, v)
        wedge = (q[:, :, self.pair_i, None] * kv[:, None, self.pair_j, :] -
                 q[:, :, self.pair_j, None] * kv[:, None, self.pair_i, :]) / math.sqrt(self.channels)
        return (dot + torch.linalg.vector_norm(wedge, dim=2)).transpose(1, 2)

    def forward(self, x):
        x = self.projection(x.transpose(1, 2))
        details = []
        for s in range(self.levels):
            details.append(self.filter(x, self.analysis_high, 2 ** s))
            x = self.filter(x, self.analysis_low, 2 ** s)
        x = self.attention(x)
        for s in reversed(range(self.levels)):
            x = self.filter(x, self.synthesis_low, 2 ** s) + self.filter(self.attention(details[s]), self.synthesis_high, 2 ** s)
        return self.norm(self.ff2(torch.relu(self.ff1(x)))).transpose(1, 2)
