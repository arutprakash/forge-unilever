import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

def load(protocol_path, dataset_path):
    with open(protocol_path) as f: p=json.load(f)
    df=pd.read_csv(dataset_path, usecols=p['features'])
    x=df[p['features']].to_numpy(dtype=np.float64)
    end=p['split']['train_end']
    mean=x[:end].mean(0); std=x[:end].std(0,ddof=0)
    std=np.where(std==0,1.,std)
    if len(x)<p['split']['test_end'] or not np.isfinite(x).all(): raise ValueError('Invalid dataset')
    return p, ((x-mean)/std).astype(np.float32)

class Windows(Dataset):
    def __init__(self,x,p,split):
        l,h=p['lookback'],p['horizon']; s=p['split']
        bounds={'train':(l,s['train_end']), 'validation':(s['train_end'],s['validation_end']), 'test':(s['validation_end'],s['test_end'])}
        start,end=bounds[split]; self.starts=range(start,end-h+1)
        if not self.starts or start<l: raise ValueError('Invalid split')
        self.x=torch.from_numpy(x); self.l=l; self.h=h
    def __len__(self): return len(self.starts)
    def __getitem__(self,i):
        t=self.starts[i]
        return self.x[t-self.l:t], self.x[t:t+self.h]
