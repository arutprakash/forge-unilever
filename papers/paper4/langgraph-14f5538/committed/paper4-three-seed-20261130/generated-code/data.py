import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

def load_data(dataset, protocol):
    raw = pd.read_csv(dataset)[protocol['features']].to_numpy(dtype=np.float64)
    end = protocol['split']['train_end']
    mean = raw[:end].mean(axis=0)
    std = raw[:end].std(axis=0, ddof=0)
    std[std == 0] = 1
    return ((raw - mean) / std).astype(np.float32)

class Windows(Dataset):
    def __init__(self, values, lookback, horizon, start, end):
        self.values, self.lookback, self.horizon = values, lookback, horizon
        self.first = max(start, lookback)
        self.length = end - horizon - self.first + 1
        if self.length <= 0:
            raise ValueError('split has no complete target windows')
    def __len__(self): return self.length
    def __getitem__(self, index):
        s = self.first + index
        return torch.from_numpy(self.values[s-self.lookback:s]), torch.from_numpy(self.values[s:s+self.horizon])
