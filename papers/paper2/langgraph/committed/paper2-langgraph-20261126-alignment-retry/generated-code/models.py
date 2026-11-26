import torch
from torch import nn

class FITS(nn.Module):
    def __init__(self, lookback, horizon, cutoff):
        super().__init__()
        self.lookback, self.horizon, self.cutoff = lookback, horizon, cutoff
        self.out_bins = min((lookback+horizon)//2, max(1, int(cutoff*(lookback+horizon)/lookback)))
        self.projection = nn.Linear(cutoff, self.out_bins, dtype=torch.cfloat)

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        scale = (x.var(dim=1, keepdim=True, unbiased=False)+1e-5).sqrt()
        z = torch.fft.rfft((x-mean)/scale, dim=1)[:, 1:self.cutoff+1, :].transpose(1,2)
        z = self.projection(z).transpose(1,2)
        total = self.lookback + self.horizon
        spectrum = torch.cat((torch.zeros_like(z[:, :1]), z, z.new_zeros(z.shape[0], total//2-self.out_bins, z.shape[2])), dim=1)
        y = torch.fft.irfft(spectrum, n=total, dim=1) * (total/self.lookback)
        return y*scale+mean
