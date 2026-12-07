import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

def load_data(dataset, p):
    df = pd.read_csv(dataset)
    values = df[p['features']].to_numpy(dtype=np.float64)
    if len(values) < p['split']['test_end'] or not np.isfinite(values).all():
        raise ValueError('Dataset has insufficient rows or non-finite values')
    train = values[:p['split']['train_end']]
    mean, std = train.mean(axis=0), train.std(axis=0, ddof=0)
    std[std == 0] = 1
    values = ((values - mean) / std).astype(np.float32)
    dates = pd.to_datetime(df[p['timestamp_column']], errors='raise')
    ticks = dates.astype('int64').to_numpy() // (p['interval_seconds'] * 1000000000)
    if not np.all(np.diff(ticks) == 1):
        raise ValueError('Timestamps do not match the protocol interval')
    # Midnight of the first day is the origin of the index, so modulo 24 is hour of day.
    origin = dates.iloc[0].normalize().value // (p['interval_seconds'] * 1000000000)
    return values, ticks - origin

class Windows(Dataset):
    def __init__(self, values, ticks, p, split):
        self.values, self.ticks = values, ticks
        self.l, self.h = p['lookback'], p['horizon']
        s = p['split']
        lo, hi = {'train': (self.l, s['train_end']), 'validation': (s['train_end'], s['validation_end']), 'test': (s['validation_end'], s['test_end'])}[split]
        self.starts = range(max(lo, self.l), hi - self.h + 1)
        if not len(self.starts): raise ValueError('Empty split: ' + split)
    def __len__(self): return len(self.starts)
    def __getitem__(self, i):
        t = self.starts[i]
        return (torch.from_numpy(self.values[t-self.l:t]), torch.from_numpy(self.values[t:t+self.h]), int(self.ticks[t-1]))
