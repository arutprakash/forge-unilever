import math
import torch
from torch import nn
from torch.nn import functional as F

class CrossGNN(nn.Module):
    def __init__(self, lookback=96, horizon=96, features=7, width=8):
        super().__init__()
        self.lookback, self.horizon, self.features = lookback, horizon, features
        # rFFT non-DC bins have period at least 2 for the fixed lookback.
        self.max_nodes = 5 * (lookback // 2)
        self.embed = nn.Linear(1, width)
        self.time_left = nn.Parameter(torch.randn(self.max_nodes, width))
        self.time_right = nn.Parameter(torch.randn(width, self.max_nodes))
        self.var_left = nn.Parameter(torch.randn(features, width))
        self.var_right = nn.Parameter(torch.randn(width, features))
        self.time_update = nn.Linear(2 * width, width)
        self.var_update = nn.Linear(2 * width, width)
        self.channel_decoder = nn.Linear(width, 1)
        self.time_decoder = nn.Linear(self.max_nodes, horizon)

    def _one(self, x):
        # Stable sorting supplies lower frequency index as the tie breaker.
        amplitudes = torch.fft.rfft(x, dim=0).abs().mean(dim=1)
        bins = torch.argsort(amplitudes[1:], descending=True, stable=True)[:5] + 1
        periods = [max(1, self.lookback // int(i)) for i in bins]
        pieces = [F.avg_pool1d(x.T.unsqueeze(0), p, p).squeeze(0).T for p in periods]
        lengths = [q.shape[0] for q in pieces]
        h = self.embed(torch.cat(pieces, dim=0).unsqueeze(-1))
        n = h.shape[0]
        a = torch.softmax(F.relu(self.time_left[:n] @ self.time_right[:, :n]), dim=-1)
        scale = torch.zeros_like(a, dtype=torch.bool)
        trend = torch.zeros_like(a, dtype=torch.bool)
        start = 0
        for p, length in zip(periods, lengths):
            idx = torch.argsort(a[:, start:start+length], dim=-1, descending=True, stable=True)[:, :min(length, math.ceil(10 / p))] + start
            scale.scatter_(1, idx, True)
            ids = torch.arange(start, start + length, device=x.device)
            trend[start:start+length, start:start+length] = (ids[:, None] - ids[None, :]).abs() <= 1
            start += length
        weights = a * (scale | trend)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        msg = torch.einsum('ij,jdc->idc', weights * (scale.to(a.dtype) + trend.to(a.dtype)), h)
        h = F.normalize(F.relu(self.time_update(torch.cat((msg, h), dim=-1))), p=2, dim=-1, eps=1e-12)
        v = torch.softmax(F.relu(self.var_left @ self.var_right), dim=-1)
        order_hi = torch.argsort(v, dim=-1, descending=True, stable=True)[:, :3]
        order_lo = torch.argsort(v, dim=-1, descending=False, stable=True)[:, :3]
        pos = torch.zeros_like(v).scatter(1, order_hi, 1.) * v
        neg = torch.zeros_like(v).scatter(1, order_lo, 1.) / v
        pos = pos / pos.sum(dim=-1, keepdim=True)
        neg = -neg / neg.sum(dim=-1, keepdim=True)
        msg = torch.einsum('ij,tjc->tic', pos + neg, h)
        h = F.normalize(F.relu(self.var_update(torch.cat((msg, h), dim=-1))), p=2, dim=-1, eps=1e-12)
        z = self.channel_decoder(h).squeeze(-1).T
        return F.linear(z, self.time_decoder.weight[:, :n], self.time_decoder.bias).T

    def forward(self, x):
        return torch.stack([self._one(sample) for sample in x])
