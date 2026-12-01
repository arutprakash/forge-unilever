import argparse
import json
import os
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from model import FITS


class Windows(Dataset):
    def __init__(self, data, lookback, horizon, target_start, target_end):
        self.data = torch.from_numpy(data)
        self.lookback, self.horizon = lookback, horizon
        self.starts = range(max(lookback, target_start), target_end - horizon + 1)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        t = self.starts[index]
        return self.data[t-self.lookback:t], self.data[t-self.lookback:t+self.horizon]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=['FITS'])
    args = parser.parse_args()
    with open('/inputs/protocol.json') as f:
        p = json.load(f)
    seed = int(p['seed'])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    tr = p['training']
    ntrain, nval = p['split']['train_end'], p['split']['validation_end']
    raw = pd.read_csv('/inputs/dataset.csv', usecols=p['features'], nrows=nval)[p['features']].to_numpy(dtype=np.float64)
    if len(raw) != nval or not np.isfinite(raw).all():
        raise ValueError('development data incomplete or nonfinite')
    mean = raw[:ntrain].mean(axis=0)
    std = raw[:ntrain].std(axis=0, ddof=0)
    std[std == 0] = 1
    data = ((raw - mean) / std).astype(np.float32)
    lookback, horizon = p['lookback'], p['horizon']
    train = Windows(data, lookback, horizon, 0, ntrain)
    val = Windows(data, lookback, horizon, ntrain, nval)
    if not len(train) or not len(val):
        raise ValueError('empty development split')
    train_loader = DataLoader(train, batch_size=tr['batch_size'], shuffle=tr['training_shuffle'], drop_last=tr['drop_last'])
    val_loader = DataLoader(val, batch_size=tr['batch_size'], shuffle=False, drop_last=False)
    model = FITS(lookback, horizon)
    optimizer = torch.optim.Adam(model.parameters(), lr=tr['learning_rate'])
    os.makedirs('checkpoints', exist_ok=True)
    checkpoint = 'checkpoints/FITS.pt'
    history, best, selected, bad = [], float('inf'), None, 0
    for epoch in range(1, tr['max_epochs'] + 1):
        schedule = tr['schedule']
        if isinstance(schedule, dict):
            if schedule.get('type') != 'exponential':
                raise ValueError('unsupported learning rate schedule')
            lr = tr['learning_rate'] * schedule['factor'] ** max(0, epoch - schedule['start_epoch'] + 1)
            for group in optimizer.param_groups:
                group['lr'] = lr
        elif schedule != 'constant':
            raise ValueError('unsupported learning rate schedule')
        lr = optimizer.param_groups[0]['lr']
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = (model(x) - y).square().mean()
            loss.backward()
            optimizer.step()
        model.eval()
        squared, count = 0.0, 0
        with torch.no_grad():
            for x, y in val_loader:
                diff = model(x)[:, -horizon:] - y[:, -horizon:]
                squared += diff.double().square().sum().item()
                count += diff.numel()
        mse = squared / count
        if not np.isfinite(mse):
            raise ValueError('nonfinite validation MSE')
        entry = {'epoch': epoch, 'learning_rate': lr, 'validation_mse': mse}
        history.append(entry)
        print(json.dumps({'event': 'epoch', 'model': args.model, 'seed': seed, **entry, 'train_windows': len(train), 'validation_windows': len(val)}), flush=True)
        if mse < best:
            best, selected, bad = mse, epoch, 0
            torch.save({'model': args.model, 'seed': seed, 'selected_epoch': epoch, 'validation_mse': mse, 'lookback': lookback, 'horizon': horizon, 'features': len(p['features']), 'cutoff': model.cutoff, 'state_dict': model.state_dict()}, checkpoint)
        else:
            bad += 1
            if bad >= tr['patience']:
                break
    evidence_path = 'training-evidence.json'
    evidence = {'models': []}
    if os.path.exists(evidence_path):
        with open(evidence_path) as f:
            evidence = json.load(f)
    records = {x['model']: x for x in evidence['models']}
    records[args.model] = {'model': args.model, 'seed': seed, 'epochs': history, 'selected_epoch': selected, 'checkpoint': checkpoint}
    evidence['models'] = [records[name] for name in p['models'] if name in records]
    with open(evidence_path, 'w') as f:
        json.dump(evidence, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
