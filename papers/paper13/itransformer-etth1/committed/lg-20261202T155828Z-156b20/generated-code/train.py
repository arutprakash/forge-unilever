import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from model import ITransformer


class Windows(Dataset):
    def __init__(self, data, lookback, horizon, first_target, end):
        self.data = torch.from_numpy(data)
        self.lookback, self.horizon = lookback, horizon
        self.first, self.end = max(lookback, first_target), end

    def __len__(self):
        return max(0, self.end - self.first - self.horizon + 1)

    def __getitem__(self, i):
        t = self.first + i
        return self.data[t-self.lookback:t], self.data[t:t+self.horizon]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=['iTransformer'])
    args = parser.parse_args()
    with open('/inputs/protocol.json') as f:
        p = json.load(f)
    seed = int(p['seed'])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(1)
    values = pd.read_csv('/inputs/dataset.csv', usecols=p['features'])[p['features']].to_numpy(dtype=np.float64)
    train_end = p['split']['train_end']; val_end = p['split']['validation_end']
    if len(values) < val_end or not np.isfinite(values[:val_end]).all():
        raise ValueError('Development data missing or nonfinite')
    mean = values[:train_end].mean(axis=0)
    std = values[:train_end].std(axis=0)
    std[std == 0] = 1
    data = ((values[:val_end] - mean) / std).astype(np.float32)
    lookback, horizon = p['lookback'], p['horizon']
    train = Windows(data, lookback, horizon, lookback, train_end)
    val = Windows(data, lookback, horizon, train_end, val_end)
    if not len(train) or not len(val):
        raise ValueError('Empty window partition')
    c = p['training']
    train_loader = DataLoader(train, batch_size=c['batch_size'], shuffle=c['training_shuffle'], drop_last=c['drop_last'])
    val_loader = DataLoader(val, batch_size=c['batch_size'], shuffle=False, drop_last=False)
    model = ITransformer(lookback, horizon)
    optimizer = torch.optim.Adam(model.parameters(), lr=c['learning_rate'])
    checkpoint = 'checkpoints/' + args.model + '.pt'
    Path('checkpoints').mkdir(exist_ok=True)
    epochs = []; best = float('inf'); selected = None; stale = 0
    for epoch in range(1, c['max_epochs'] + 1):
        schedule = c['schedule']
        if isinstance(schedule, dict):
            if schedule.get('type') != 'exponential':
                raise ValueError('Unsupported schedule')
            lr = c['learning_rate'] * schedule['factor'] ** max(0, epoch - schedule['start_epoch'] + 1)
            for group in optimizer.param_groups: group['lr'] = lr
        elif schedule != 'constant':
            raise ValueError('Unsupported schedule')
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad(); loss = (model(x) - y).square().mean(); loss.backward(); optimizer.step()
        model.eval(); total = 0.0; count = 0
        with torch.no_grad():
            for x, y in val_loader:
                diff = model(x) - y
                total += diff.square().sum().item(); count += diff.numel()
        score = total / count
        if not np.isfinite(score): raise ValueError('Nonfinite validation MSE')
        lr = optimizer.param_groups[0]['lr']
        record = {'epoch': epoch, 'learning_rate': lr, 'validation_mse': score}
        epochs.append(record)
        print(json.dumps({'event':'epoch', 'model':args.model, 'seed':seed, **record, 'train_windows':len(train), 'validation_windows':len(val)}), flush=True)
        if score < best:
            best = score; selected = epoch; stale = 0
            torch.save({'model':args.model, 'seed':seed, 'selected_epoch':selected, 'validation_mse':best, 'lookback':lookback, 'horizon':horizon, 'features':len(p['features']), 'state_dict':model.state_dict()}, checkpoint)
        else:
            stale += 1
        if stale >= c['patience']: break
    evidence_path = Path('training-evidence.json')
    evidence = json.loads(evidence_path.read_text()) if evidence_path.exists() else {'models': []}
    entry = {'model':args.model, 'seed':seed, 'epochs':epochs, 'selected_epoch':selected, 'checkpoint':checkpoint}
    entries = {e['model']: e for e in evidence['models']}
    entries[args.model] = entry
    evidence['models'] = [entries[m] for m in p['models'] if m in entries]
    evidence_path.write_text(json.dumps(evidence, indent=2) + '\n')


if __name__ == '__main__': main()
