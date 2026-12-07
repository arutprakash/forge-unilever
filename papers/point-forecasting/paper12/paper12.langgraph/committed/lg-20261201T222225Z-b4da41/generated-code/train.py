import argparse
import json
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from model import TimeMixer

class Windows(Dataset):
    def __init__(self, data, starts, lookback, horizon):
        self.data = torch.from_numpy(data)
        self.starts = starts
        self.lookback, self.horizon = lookback, horizon
    def __len__(self): return len(self.starts)
    def __getitem__(self, idx):
        i = self.starts[idx]; j = i+self.lookback
        return self.data[i:j], self.data[j:j+self.horizon]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); args = ap.parse_args()
    p = json.loads(Path('/inputs/protocol.json').read_text())
    if args.model not in p['models'] or args.model != 'TimeMixer': raise ValueError('unknown model')
    seed = int(p['seed']); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(1)
    raw = pd.read_csv('/inputs/dataset.csv', usecols=p['features'])[p['features']].to_numpy(dtype=np.float64)
    end, val_end = p['split']['train_end'], p['split']['validation_end']
    if len(raw) < val_end: raise ValueError('insufficient development rows')
    raw = raw[:val_end]; mean = raw[:end].mean(axis=0); std = raw[:end].std(axis=0); std[std == 0] = 1
    data = ((raw-mean)/std).astype(np.float32)
    if not np.isfinite(data).all(): raise ValueError('nonfinite data')
    L, H = p['lookback'], p['horizon']; t=p['training']
    train = Windows(data, range(0,end-L-H+1),L,H)
    val = Windows(data, range(end-L,val_end-L-H+1),L,H)
    if not len(train) or not len(val): raise ValueError('empty partition')
    train_loader=DataLoader(train,batch_size=t['batch_size'],shuffle=t['training_shuffle'],drop_last=t['drop_last'])
    val_loader=DataLoader(val,batch_size=t['batch_size'],shuffle=False,drop_last=False)
    model=TimeMixer(L,H,len(p['features'])); opt=torch.optim.Adam(model.parameters(),lr=t['learning_rate'])
    checkpoint='checkpoints/'+args.model+'.pt'; Path('checkpoints').mkdir(exist_ok=True)
    epochs=[]; best=float('inf'); selected=None; stale=0
    for epoch in range(1,t['max_epochs']+1):
        schedule=t['schedule']
        if isinstance(schedule,dict):
            if schedule['type'] != 'exponential': raise ValueError('unsupported schedule')
            lr=t['learning_rate']*schedule['factor']**max(0,epoch-schedule['start_epoch']+1)
            for group in opt.param_groups: group['lr']=lr
        elif schedule != 'constant': raise ValueError('unsupported schedule')
        model.train()
        for x,y in train_loader:
            opt.zero_grad(); loss=(model(x)-y).square().mean(); loss.backward(); opt.step()
        model.eval(); total=0.; count=0
        with torch.no_grad():
            for x,y in val_loader:
                err=(model(x)-y).square(); total+=err.double().sum().item(); count+=err.numel()
        mse=total/count; lr=opt.param_groups[0]['lr']
        if not np.isfinite(mse): raise ValueError('nonfinite validation MSE')
        record={'epoch':epoch,'learning_rate':lr,'validation_mse':mse}; epochs.append(record)
        print(json.dumps({'event':'epoch','model':args.model,'seed':seed,**record,'train_windows':len(train),'validation_windows':len(val)},allow_nan=False),flush=True)
        if mse < best:
            best=mse; selected=epoch; stale=0
            torch.save({'state_dict':model.state_dict(),'lookback':L,'horizon':H,'features':len(p['features']),'model':args.model,'seed':seed,'selected_epoch':epoch,'validation_mse':mse},checkpoint)
        else:
            stale+=1
            if stale >= t['patience']: break
    evidence_path=Path('training-evidence.json')
    evidence=json.loads(evidence_path.read_text()) if evidence_path.exists() else {'models':[]}
    entries={e['model']:e for e in evidence['models']}
    entries[args.model]={'model':args.model,'seed':seed,'epochs':epochs,'selected_epoch':selected,'checkpoint':checkpoint}
    evidence['models']=[entries[name] for name in p['models'] if name in entries]
    evidence_path.write_text(json.dumps(evidence,indent=2,allow_nan=False)+'\n')
if __name__ == '__main__': main()
