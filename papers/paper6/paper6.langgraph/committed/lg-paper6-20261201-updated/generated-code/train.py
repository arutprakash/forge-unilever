import argparse
import json
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from model import CrossGNN

class Windows(Dataset):
    def __init__(self, data, starts, lookback, horizon):
        self.data = torch.from_numpy(data)
        self.starts = starts
        self.lookback, self.horizon = lookback, horizon
    def __len__(self): return len(self.starts)
    def __getitem__(self, i):
        s = self.starts[i]; t = s + self.lookback
        return self.data[s:t], self.data[t:t+self.horizon]

def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--model', required=True); args = parser.parse_args()
    with open('/inputs/protocol.json') as f: p = json.load(f)
    if args.model not in p['models'] or args.model != 'CrossGNN': raise ValueError('Unknown model')
    seed = int(p['seed']); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(1)
    cfg = p['training']; l = p['lookback']; h = p['horizon']; end = p['split']['train_end']; val_end = p['split']['validation_end']
    raw = pd.read_csv('/inputs/dataset.csv', usecols=p['features'], nrows=val_end)[p['features']].to_numpy(dtype=np.float64)
    if len(raw) != val_end or not np.isfinite(raw).all(): raise ValueError('Invalid development data')
    mean = raw[:end].mean(axis=0); std = raw[:end].std(axis=0); std[std == 0] = 1
    data = ((raw - mean) / std).astype(np.float32)
    train = Windows(data, range(0, end-l-h+1), l, h)
    val = Windows(data, range(end-l, val_end-l-h+1), l, h)
    tr = DataLoader(train, batch_size=cfg['batch_size'], shuffle=cfg['training_shuffle'], drop_last=cfg['drop_last'])
    va = DataLoader(val, batch_size=cfg['batch_size'], shuffle=False, drop_last=False)
    net = CrossGNN(l, h, len(p['features'])); opt = torch.optim.Adam(net.parameters(), lr=cfg['learning_rate'])
    Path('checkpoints').mkdir(exist_ok=True); path = 'checkpoints/CrossGNN.pt'
    epochs = []; best = float('inf'); bad = 0; selected = None
    for epoch in range(1, cfg['max_epochs'] + 1):
        schedule = cfg['schedule']
        if isinstance(schedule, dict):
            if schedule.get('type') != 'exponential': raise ValueError('Unsupported schedule')
            lr = cfg['learning_rate'] * schedule['factor'] ** max(0, epoch - schedule['start_epoch'] + 1)
            for group in opt.param_groups: group['lr'] = lr
        elif schedule != 'constant': raise ValueError('Unsupported schedule')
        net.train()
        for x, y in tr:
            opt.zero_grad(); loss = torch.nn.functional.mse_loss(net(x), y); loss.backward(); opt.step()
        net.eval(); total = 0.; count = 0
        with torch.no_grad():
            for x, y in va:
                diff = net(x) - y; total += diff.square().sum().item(); count += y.numel()
        score = total / count
        if not np.isfinite(score): raise ValueError('Non-finite validation score')
        lr = float(opt.param_groups[0]['lr']); record = {'epoch':epoch, 'learning_rate':lr, 'validation_mse':score}; epochs.append(record)
        print(json.dumps({'event':'epoch','model':args.model,'seed':seed,**record,'train_windows':len(train),'validation_windows':len(val)}), flush=True)
        if score < best:
            best = score; selected = epoch; bad = 0
            torch.save({'state_dict':net.state_dict(), 'model':args.model, 'seed':seed, 'selected_epoch':epoch, 'validation_mse':score, 'lookback':l, 'horizon':h, 'features':len(p['features'])}, path)
        else:
            bad += 1
            if bad >= cfg['patience']: break
    entry = {'model':args.model, 'seed':seed, 'epochs':epochs, 'selected_epoch':selected, 'checkpoint':path}
    evidence_path = Path('training-evidence.json')
    evidence = json.loads(evidence_path.read_text()) if evidence_path.exists() else {'models':[]}
    entries = {e['model']:e for e in evidence['models']}; entries[args.model] = entry
    evidence['models'] = [entries[m] for m in p['models'] if m in entries]
    evidence_path.write_text(json.dumps(evidence, indent=2) + '\n')
if __name__ == '__main__': main()
