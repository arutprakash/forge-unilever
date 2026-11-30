import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

def load_data(path, p, end=None):
    frame = pd.read_csv(path, usecols=p['features'], nrows=end)
    a = frame.loc[:, p['features']].to_numpy(dtype=np.float64)
    if len(a) < p['split']['train_end'] or not np.isfinite(a).all():
        raise ValueError('invalid data or insufficient training rows')
    train = a[:p['split']['train_end']]
    mean, std = train.mean(axis=0), train.std(axis=0, ddof=0)
    std = np.where(std == 0, 1, std)
    return ((a - mean) / std).astype(np.float32)

class Windows(Dataset):
    def __init__(self, a, p, start, end):
        self.a, self.l, self.h = a, p['lookback'], p['horizon']
        self.start, self.stop = max(start, self.l), end - self.h + 1
        if self.stop <= self.start or len(a) < end:
            raise ValueError('invalid split or insufficient rows')
    def __len__(self): return self.stop - self.start
    def __getitem__(self, i):
        t = self.start + i
        return torch.from_numpy(self.a[t-self.l:t]), torch.from_numpy(self.a[t:t+self.h])
