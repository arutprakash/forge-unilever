import argparse
import json
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from model import SimpleTM

class Windows(Dataset):
    def __init__(self, data, starts, lookback, horizon):
        self.data, self.starts, self.lookback, self.horizon = data, starts, lookback, horizon
    def __len__(self): return len(self.starts)
    def __getitem__(self, idx):
        t = self.starts[idx]
        return self.data[t-self.lookback:t], self.data[t:t+self.horizon]

def main():
    p = argparse.ArgumentParser(); p.add_argument('--model', required=True); args = p.parse_args()
    protocol = json.loads(Path('/inputs/protocol.json').read_text())
    if args.model not in protocol['models'] or args.model != 'SimpleTM': raise ValueError('unknown model')
    seed = int(protocol['seed']); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(1)
    L, H = protocol['lookback'], protocol['horizon']
    end, vend = protocol['split']['train_end'], protocol['split']['validation_end']
    raw = pd.read_csv('/inputs/dataset.csv', usecols=protocol['features'])[protocol['features']].to_numpy(dtype=np.float64)
    if len(raw) < vend: raise ValueError('insufficient development rows')
    raw = raw[:vend]; mean = raw[:end].mean(0); std = raw[:end].std(0); std[std == 0] = 1
    data = torch.tensor((raw-mean)/std, dtype=torch.float32)
    train = Windows(data, range(L, end-H+1), L, H)
    val = Windows(data, range(end, vend-H+1), L, H)
    controls = protocol['training']; batch = controls['batch_size']
    train_loader = DataLoader(train, batch_size=batch, shuffle=controls['training_shuffle'], drop_last=controls['drop_last'])
    val_loader = DataLoader(val, batch_size=batch, shuffle=False, drop_last=False)
    model = SimpleTM(L, H, len(protocol['features']))
    opt = torch.optim.Adam(model.parameters(), lr=controls['learning_rate'])
    epochs=[]; best=float('inf'); bad=0; selected=0
    path=Path('checkpoints') / (args.model+'.pt'); path.parent.mkdir(exist_ok=True)
    for epoch in range(1, controls['max_epochs']+1):
        schedule=controls['schedule']
        if isinstance(schedule, dict):
            if schedule['type'] != 'exponential': raise ValueError('unsupported schedule')
            lr=controls['learning_rate'] * schedule['factor'] ** max(0, epoch-schedule['start_epoch']+1)
            for group in opt.param_groups: group['lr']=lr
        elif schedule != 'constant': raise ValueError('unsupported schedule')
        model.train()
        for x,y in train_loader:
            opt.zero_grad(); loss=torch.nn.functional.mse_loss(model(x),y); loss.backward(); opt.step()
        model.eval(); total=0.; count=0
        with torch.no_grad():
            for x,y in val_loader:
                total += torch.nn.functional.mse_loss(model(x), y, reduction='sum').item(); count += y.numel()
        score=total/count; lr=opt.param_groups[0]['lr']
        if not np.isfinite(score): raise ValueError('nonfinite validation MSE')
        entry={'epoch':epoch,'learning_rate':lr,'validation_mse':score}; epochs.append(entry)
        print(json.dumps({'event':'epoch','model':args.model,'seed':seed,**entry,'train_windows':len(train),'validation_windows':len(val)}), flush=True)
        if score < best:
            best=score; selected=epoch; bad=0
            torch.save({'state_dict':model.state_dict(),'model':args.model,'seed':seed,'selected_epoch':epoch,'validation_mse':score,'lookback':L,'horizon':H,'channels':len(protocol['features'])},path)
        else:
            bad += 1
            if bad >= controls['patience']: break
    evidence_path=Path('training-evidence.json')
    evidence=json.loads(evidence_path.read_text()) if evidence_path.exists() else {'models':[]}
    record={'model':args.model,'seed':seed,'epochs':epochs,'selected_epoch':selected,'checkpoint':str(path)}
    by_model={e['model']:e for e in evidence['models']}; by_model[args.model]=record
    evidence['models']=[by_model[name] for name in protocol['models'] if name in by_model]
    evidence_path.write_text(json.dumps(evidence, indent=2))
if __name__ == '__main__': main()
