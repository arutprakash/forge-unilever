import torch
from torch import nn

class TimeEmb(nn.Module):
    def __init__(self, lookback, horizon, features, embeddings):
        super().__init__()
        self.lookback = lookback
        f = lookback // 2 + 1
        self.bank = nn.Parameter(torch.randn(embeddings, f, features) * 0.02)
        self.filter_real = nn.Parameter(torch.ones(f, 1))
        self.filter_imag = nn.Parameter(torch.zeros(f, 1))
        self.fc1 = nn.Linear(lookback, 512)
        self.fc2 = nn.Linear(512, horizon)

    def forward(self, x, slot):
        mean = x.mean(dim=1, keepdim=True).detach()
        std = (x.var(dim=1, unbiased=False, keepdim=True) + 1e-5).sqrt().detach()
        spectrum = torch.fft.rfft((x - mean) / std, dim=1)
        static = self.bank[slot % self.bank.shape[0]]
        weight = torch.complex(self.filter_real, self.filter_imag)
        fused = (spectrum - static) * weight + static
        signal = torch.fft.irfft(fused, n=self.lookback, dim=1)
        result = self.fc2(torch.relu(self.fc1(signal.transpose(1, 2)))).transpose(1, 2)
        return result * std + mean
