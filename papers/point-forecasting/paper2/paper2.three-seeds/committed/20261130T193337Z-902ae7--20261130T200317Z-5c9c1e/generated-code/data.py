import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

def load_data(dataset, protocol):
    with open(protocol) as f: p=json.load(f)
    frame=pd.read_csv(dataset, usecols=p['features'])
    values=frame[p['features']].to_numpy(dtype=np.float64)
    n=p['split']['train_end']
    mean=values[:n].mean(axis=0); std=values[:n].std(axis=0, ddof=0)
    std=np.where(std == 0, 1, std)
    return p, ((values-mean)/std).astype(np.float32)

class Windows(Dataset):
    def __init__(self, data, lookback, horizon, start, end):
        self.data=torch.from_numpy(data); self.l=lookback; self.h=horizon
        self.start=max(start,lookback); self.end=end-horizon+1
        if self.end <= self.start: raise ValueError('split has no complete windows')
    def __len__(self): return self.end-self.start
    def __getitem__(self, index):
        t=self.start+index
        return self.data[t-self.l:t], self.data[t:t+self.h]
