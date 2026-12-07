import numpy as np
import pandas as pd
import torch
from torch import nn

torch.set_num_threads(1)

def load_data(dataset, p):
    df = pd.read_csv(dataset)
    x = df[p['features']].to_numpy(dtype=np.float64)
    end = p['split']['train_end']
    mean = x[:end].mean(axis=0)
    std = x[:end].std(axis=0, ddof=0)
    std = np.where(std == 0, 1., std)
    return (x - mean) / std

def windows(x, starts, L, H, channel):
    starts = np.asarray(starts)
    xx = x[starts[:, None] - L + np.arange(L), channel]
    yy = x[starts[:, None] + np.arange(H), channel]
    return xx, yy

class Forecast(nn.Module):
    def __init__(self, L, H, channels, normalized):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(channels, L, H, dtype=torch.float64))
        self.bias = nn.Parameter(torch.zeros(channels, H, dtype=torch.float64))
        self.normalized = normalized
    def forward(self, x):
        # input and output [batch, time, channel]
        z = x.transpose(1, 2)
        if self.normalized:
            m = z.mean(dim=-1, keepdim=True)
            s = z.std(dim=-1, correction=0, keepdim=True)
            y = torch.einsum('bcl,clh->bch', z-m, self.weight) + (s+1e-8)*self.bias + m
        else:
            y = torch.einsum('bcl,clh->bch', z, self.weight) + self.bias
        return y.transpose(1, 2)

def predict(model, x, starts, L, H, batch):
    model.eval()
    out=[]
    with torch.no_grad():
        for i in range(0, len(starts), batch):
            s=np.asarray(starts[i:i+batch])
            xx=x[s[:,None]-L+np.arange(L)]
            out.append(model(torch.from_numpy(xx)).numpy())
    return np.concatenate(out, axis=0)

def make_model(p, name):
    return Forecast(p['lookback'], p['horizon'], len(p['features']), name == 'OLS_IN')
