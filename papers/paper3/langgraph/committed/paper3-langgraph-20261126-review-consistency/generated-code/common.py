import numpy as np
import pandas as pd
import torch
from torch import nn

class Forecaster(nn.Module):
    def __init__(self,name,lookback,horizon):
        super().__init__(); self.name=name; self.linear=nn.Linear(lookback,horizon)
    def forward(self,x):
        x=x.transpose(1,2)
        if self.name=='OLS_IN':
            mean=x.mean(dim=-1,keepdim=True)
            scale=x.std(dim=-1,keepdim=True,unbiased=False)+1e-5
            out=self.linear((x-mean)/scale)*scale+mean
        else: out=self.linear(x)
        return out.transpose(1,2)

def build_model(name,L,H):
    if name not in ('OLS','OLS_IN'): raise ValueError(name)
    return Forecaster(name,L,H)

def load_data(path,p,mean=None,std=None,limit=None):
    df=pd.read_csv(path, nrows=limit); a=df.loc[:,p['features']].to_numpy(dtype=np.float64)
    if len(a)<(limit if limit is not None else p['split']['test_end']) or not np.isfinite(a).all(): raise ValueError('invalid input data')
    if mean is None:
        train=a[:p['split']['train_end']]; mean=train.mean(axis=0); std=train.std(axis=0,ddof=0)
        std=np.where(std==0,1.,std)
    return (a-np.asarray(mean))/np.asarray(std),np.asarray(mean),np.asarray(std)

def windows(data,L,H,start,stop,batch_size):
    assert start>=L and stop<=len(data)-H+1 and start<stop
    for i in range(start,stop,batch_size):
        indices=range(i,min(i+batch_size,stop))
        x=np.stack([data[t-L:t] for t in indices]); y=np.stack([data[t:t+H] for t in indices])
        yield torch.from_numpy(x),torch.from_numpy(y)

def predict_batches(model,data,L,H,start,end,batch_size,with_targets=False):
    model.eval(); preds=[]; ys=[]
    with torch.no_grad():
        for x,y in windows(data,L,H,start,end-H+1,batch_size):
            pred=model(x.to(dtype=next(model.parameters()).dtype)); preds.append(pred.cpu().numpy())
            if with_targets: ys.append(y.numpy())
    pred=np.concatenate(preds)
    return (pred,np.concatenate(ys)) if with_targets else pred
