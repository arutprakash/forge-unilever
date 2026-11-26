import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

def load_protocol(path='/inputs/protocol.json'):
    with open(path) as f:
        return json.load(f)

def load_data(p, path='/inputs/dataset.csv'):
    frame = pd.read_csv(path, usecols=p['features'])
    raw = frame[p['features']].to_numpy(dtype=np.float64)
    n = p['split']['train_end']
    mean, std = raw[:n].mean(0), raw[:n].std(0, ddof=0)
    if not np.isfinite(raw).all() or (std == 0).any():
        raise ValueError('nonfinite data or zero-variance channel')
    return ((raw - mean) / std).astype(np.float32)

class Windows(Dataset):
    def __init__(self, data, lookback, horizon, target_start, target_end):
        self.data = torch.from_numpy(data)
        self.L, self.H = lookback, horizon
        self.first = max(lookback, target_start)
        self.count = target_end - horizon - self.first + 1
        if self.count <= 0 or target_end > len(data):
            raise ValueError('invalid or empty split')
    def __len__(self): return self.count
    def __getitem__(self, i):
        t = self.first + i
        return self.data[t-self.L:t], self.data[t:t+self.H]
