import argparse
import json
import math
import os
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from data import load_data, load_protocol, Windows
from models import Forecast
from predict import predict

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def learning_rate(base, schedule, epoch):
    if schedule == 'constant': return base
    if isinstance(schedule, dict) and schedule.get('type') == 'exponential':
        return base * schedule['factor'] ** max(0, epoch - schedule['start_epoch'] + 1)
    raise ValueError('unknown schedule')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    p = load_protocol(); cfg = p['training']; split = p['split']
    data = load_data(p)
    train = Windows(data, p['lookback'], p['horizon'], 0, split['train_end'])
    if args.smoke:
        seed_all(p['seed'])
        x, y = next(iter(DataLoader(train, batch_size=4, shuffle=False)))
        results = {}
        for name in p['models']:
            model = Forecast(name, p['lookback'], p['horizon'])
            opt = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
            opt.zero_grad(); pred = model(x); loss = ((pred-y)**2).mean(); loss.backward(); opt.step()
            if not math.isfinite(loss.item()): raise ValueError('nonfinite smoke loss')
            results[name] = {'loss': loss.item(), 'prediction_shape': list(pred.shape)}
        with open('smoke-results.json','w') as f:
            json.dump({'loss': results[p['models'][0]]['loss'], 'prediction_shape': results[p['models'][0]]['prediction_shape'], 'models': results}, f, indent=2)
        print(results)
        return
    val = Windows(data, p['lookback'], p['horizon'], split['train_end'], split['validation_end'])
    os.makedirs('output', exist_ok=True); os.makedirs('checkpoints', exist_ok=True)
    summary = {}; last_loss = None
    for name in p['models']:
        seed_all(p['seed']); start = time.monotonic()
        model = Forecast(name, p['lookback'], p['horizon'])
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
        trloader = DataLoader(train, batch_size=cfg['batch_size'], shuffle=cfg['training_shuffle'], drop_last=cfg['drop_last'])
        vloader = DataLoader(val, batch_size=cfg['batch_size'], shuffle=False, drop_last=False)
        best = float('inf'); bad = 0; best_epoch = 0
        with open(f'{name}.log', 'w', buffering=1) as log:
            for epoch in range(1, cfg['max_epochs'] + 1):
                lr = learning_rate(cfg['learning_rate'], cfg['schedule'], epoch)
                for group in optimizer.param_groups: group['lr'] = lr
                model.train(); total = 0.; count = 0
                for x, y in trloader:
                    optimizer.zero_grad(); pred = model(x); loss = ((pred-y)**2).mean()
                    if not torch.isfinite(loss): raise ValueError('nonfinite training loss')
                    loss.backward(); optimizer.step()
                    total += loss.item() * y.numel(); count += y.numel()
                last_loss = total/count
                model.eval(); vsum = 0.; vn = 0
                with torch.no_grad():
                    for x, y in vloader:
                        vsum += ((model(x)-y)**2).sum().item(); vn += y.numel()
                vl = vsum/vn
                if not math.isfinite(vl): raise ValueError('nonfinite validation loss')
                print(f'epoch={epoch} lr={lr:.12g} train_mse={last_loss:.9g} validation_mse={vl:.9g}', file=log)
                if vl < best:
                    best = vl; best_epoch = epoch; bad = 0
                    torch.save({'model': name, 'lookback': p['lookback'], 'horizon': p['horizon'], 'features': p['features'], 'epoch': epoch, 'validation_mse': vl, 'state_dict': model.state_dict()}, f'checkpoints/{name}.pt')
                else:
                    bad += 1
                    if bad >= cfg['patience']: break
            elapsed = time.monotonic() - start
            print(f'best_epoch={best_epoch} best_validation_mse={best:.9g} training_seconds={elapsed:.3f}', file=log)
        summary[name] = {'best_epoch': best_epoch, 'validation_mse': best, 'training_seconds': elapsed}
    # Test windows and targets are accessed only after all models have selected checkpoints.
    test = Windows(data, p['lookback'], p['horizon'], split['validation_end'], split['test_end'])
    loader = DataLoader(test, batch_size=cfg['batch_size'], shuffle=False, drop_last=False)
    for name in p['models']:
        ckpt = torch.load(f'checkpoints/{name}.pt', map_location='cpu', weights_only=True)
        model = Forecast(name, p['lookback'], p['horizon']); model.load_state_dict(ckpt['state_dict'])
        np.save(f'output/{name}.npy', predict(model, loader))
    with open('training-results.json', 'w') as f:
        json.dump({'final_loss': last_loss, 'models': summary}, f, indent=2, allow_nan=False)
if __name__ == '__main__': main()
