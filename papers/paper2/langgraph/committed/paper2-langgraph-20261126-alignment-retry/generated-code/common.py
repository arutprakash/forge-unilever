import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

class Windows(Dataset):
    def __init__(self, data, lookback, horizon, start, end):
        self.data=torch.from_numpy(data)
        self.lookback=lookback
        self.horizon=horizon
        self.start=start
        self.count=end-start-horizon+1
        if self.count <= 0 or start < lookback:
            raise ValueError('Invalid split or insufficient context')
    def __len__(self): return self.count
    def __getitem__(self, i):
        t=self.start+i
        return self.data[t-self.lookback:t], self.data[t:t+self.horizon]

def load_data(dataset, protocol):
    with open(protocol) as f: p=json.load(f)
    x=pd.read_csv(dataset, usecols=p['features'])[p['features']].to_numpy(dtype=np.float64)
    s=p['split']; n=s['train_end']
    if len(x)<s['test_end'] or not np.isfinite(x).all(): raise ValueError('Invalid input data')
    mean=x[:n].mean(axis=0); std=x[:n].std(axis=0,ddof=0)
    std=np.where(std==0,1,std)
    return p, ((x-mean)/std).astype(np.float32)
