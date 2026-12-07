import torch
from torch import nn


class FITS(nn.Module):
    def __init__(self, lookback=360, horizon=96, cutoff=60):
        super().__init__()
        self.lookback, self.horizon, self.cutoff = lookback, horizon, cutoff
        self.output_length = lookback + horizon
        self.output_bins = int(cutoff * self.output_length / lookback)
        if self.output_bins > self.output_length // 2:
            raise ValueError('interpolated bins exceed output spectrum')
        self.interpolation = nn.Linear(cutoff, self.output_bins, dtype=torch.cfloat)

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        scale = (x.var(dim=1, keepdim=True, unbiased=False) + 1e-5).sqrt()
        normalized = (x - mean) / scale
        spectrum = torch.fft.rfft(normalized, dim=1)
        selected = spectrum[:, 1:self.cutoff + 1, :].transpose(1, 2)
        interpolated = self.interpolation(selected).transpose(1, 2)
        zeros_dc = interpolated.new_zeros((x.shape[0], 1, x.shape[2]))
        zeros_high = interpolated.new_zeros((x.shape[0], self.output_length // 2 - self.output_bins, x.shape[2]))
        padded = torch.cat((zeros_dc, interpolated, zeros_high), dim=1)
        reconstructed = torch.fft.irfft(padded, n=self.output_length, dim=1)
        return reconstructed * (self.output_length / self.lookback) * scale + mean
