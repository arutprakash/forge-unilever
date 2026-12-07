import argparse
import json
import math
import os
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from model import ForecastModel

class Windows(Dataset):
    def __init__(self, data, lookback, horizon, first_target, end):
        self.data = torch.from_numpy(data)
        self.lookback, self.horizon = lookback, horizon
        self.first = max(first_target, lookback)
        self.count = end - horizon - self.first + 1
        if self.count <= 0:
            raise ValueError('no eligible windows')
    def __len__(self):
        return self.count
    def __getitem__(self, i):
        t = self.first + i
        return self.data[t-self.lookback:t], self.data[t:t+self.horizon]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    args = parser.parse_args()
    with open('/inputs/protocol.json') as f:
        p = json.load(f)
    if args.model not in p['models']:
        raise ValueError('model is not in protocol')
    seed = int(p['seed'])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(1)
    cfg = p['training']; lookback = p['lookback']; horizon = p['horizon']
    train_end = p['split']['train_end']; val_end = p['split']['validation_end']
    raw = pd.read_csv('/inputs/dataset.csv', usecols=p['features'], nrows=val_end)[p['features']].to_numpy(dtype=np.float64)
    if len(raw) != val_end or not np.isfinite(raw).all():
        raise ValueError('invalid development data')
    mean = raw[:train_end].mean(axis=0); std = raw[:train_end].std(axis=0, ddof=0)
    std[std == 0] = 1
    data = ((raw - mean) / std).astype(np.float32)
    train = Windows(data, lookback, horizon, 0, train_end)
    val = Windows(data, lookback, horizon, train_end, val_end)
    train_loader = DataLoader(train, batch_size=cfg['batch_size'], shuffle=cfg['training_shuffle'], drop_last=cfg['drop_last'])
    val_loader = DataLoader(val, batch_size=cfg['batch_size'], shuffle=False, drop_last=False)
    model = ForecastModel(args.model, lookback, horizon)
    if cfg['optimizer'] != 'Adam': raise ValueError('unsupported optimizer')
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    schedule = cfg['schedule']
    epochs = []; best = float('inf'); bad = 0; selected = None
    os.makedirs('checkpoints', exist_ok=True)
    path = 'checkpoints/' + args.model + '.pt'
    for epoch in range(1, cfg['max_epochs'] + 1):
        if schedule == 'constant':
            lr = cfg['learning_rate']
        elif isinstance(schedule, dict) and schedule.get('type') == 'exponential':
            lr = cfg['learning_rate'] * schedule['factor'] ** max(0, epoch - schedule['start_epoch'] + 1)
        else:
            raise ValueError('unsupported schedule')
        for group in optimizer.param_groups: group['lr'] = lr
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad(); loss = torch.nn.functional.mse_loss(model(x), y); loss.backward(); optimizer.step()
        model.eval(); total = 0.0; count = 0
        with torch.no_grad():
            for x, y in val_loader:
                err = model(x) - y
                total += torch.sum(err.double() ** 2).item(); count += err.numel()
        score = total / count
        if not math.isfinite(score): raise ValueError('nonfinite validation loss')
        record = {'epoch': epoch, 'learning_rate': lr, 'validation_mse': score}
        epochs.append(record)
        print(json.dumps({'event':'epoch','model':args.model,'seed':seed, **record, 'train_windows':len(train),'validation_windows':len(val)}, allow_nan=False), flush=True)
        if score < best:
            best = score; selected = epoch; bad = 0
            torch.save({'model':args.model, 'lookback':lookback, 'horizon':horizon, 'features':len(p['features']), 'seed':seed, 'selected_epoch':epoch, 'validation_mse':score, 'state_dict':model.state_dict()}, path)
        else:
            bad += 1
            if bad >= cfg['patience']: break
    entry = {'model':args.model,'seed':seed,'epochs':epochs,'selected_epoch':selected,'checkpoint':path}
    evidence_path = 'training-evidence.json'
    if os.path.exists(evidence_path):
        with open(evidence_path) as f: evidence = json.load(f)
    else: evidence = {'models': []}
    entries = {e['model']: e for e in evidence['models']}
    entries[args.model] = entry
    evidence['models'] = [entries[name] for name in p['models'] if name in entries]
    with open(evidence_path, 'w') as f: json.dump(evidence, f, indent=2, allow_nan=False)

if __name__ == '__main__': main()
