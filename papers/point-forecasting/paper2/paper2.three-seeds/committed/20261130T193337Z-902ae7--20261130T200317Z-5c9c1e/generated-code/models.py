import torch
from torch import nn

class FITS(nn.Module):
    def __init__(self, lookback, horizon, cutoff):
        super().__init__()
        self.lookback, self.horizon, self.cutoff = lookback, horizon, cutoff
        self.out_bins = min((lookback + horizon)//2, int(cutoff * (lookback+horizon)/lookback))
        self.linear = nn.Linear(cutoff, self.out_bins, dtype=torch.cfloat)

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        scale = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + 1e-5)
        z = (x-mean)/scale
        spectrum = torch.fft.rfft(z, dim=1)[:, 1:self.cutoff+1, :].transpose(1,2)
        projected = self.linear(spectrum).transpose(1,2)
        n = self.lookback + self.horizon
        # Zero DC and unmodelled high frequencies, explicitly retaining the Nyquist slot.
        freq = torch.cat((projected.new_zeros(projected.shape[0],1,projected.shape[2]), projected,
                          projected.new_zeros(projected.shape[0], n//2-self.out_bins, projected.shape[2])), dim=1)
        y = torch.fft.irfft(freq, n=n, dim=1) * (n/self.lookback)
        return y*scale + mean
