import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

def load_data(dataset, protocol, end_row=None):
    end_row = protocol['split']['test_end'] if end_row is None else end_row
    frame = pd.read_csv(dataset, usecols=protocol['features'], nrows=end_row)
    a = frame[protocol['features']].to_numpy(dtype=np.float64)
    end = protocol['split']['train_end']
    if len(a) < end_row or not np.isfinite(a).all():
        raise ValueError('Dataset too short or contains non-finite values')
    mean = a[:end].mean(axis=0)
    std = a[:end].std(axis=0, ddof=0)
    std[std == 0] = 1.0
    return ((a - mean) / std).astype(np.float32)

class Windows(Dataset):
    def __init__(self, data, lookback, horizon, start, end):
        self.data, self.lookback, self.horizon = torch.from_numpy(data), lookback, horizon
        self.start, self.end = max(start, lookback), end
        if self.end - self.horizon < self.start:
            raise ValueError('No complete windows in split')
    def __len__(self):
        return self.end - self.horizon - self.start + 1
    def __getitem__(self, i):
        t = self.start + i
        return self.data[t-self.lookback:t], self.data[t:t+self.horizon]

def loader(data, p, split, shuffle=False):
    s = p['split']
    bounds = {'train': (0, s['train_end']), 'validation': (s['train_end'], s['validation_end']), 'test': (s['validation_end'], s['test_end'])}
    return DataLoader(Windows(data, p['lookback'], p['horizon'], *bounds[split]), batch_size=p['training']['batch_size'], shuffle=shuffle, drop_last=False, num_workers=0)
