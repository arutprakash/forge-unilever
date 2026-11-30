import argparse, json, random, time, math, os
import numpy as np
import torch
from torch.utils.data import DataLoader
from models import Forecast
from data import load_data, Windows
from predict import predict

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--smoke', action='store_true'); args = ap.parse_args()
    torch.set_num_threads(1)
    with open('/inputs/protocol.json') as f: p = json.load(f)
    seed = p['seed']; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    tr = p['training']; split = p['split']; L = p['lookback']; H = p['horizon']
    a = load_data('/inputs/dataset.csv', p, split['train_end'] if args.smoke else split['validation_end'])
    train = Windows(a, p, L, split['train_end'])
    loader = DataLoader(train, batch_size=min(4, tr['batch_size']) if args.smoke else tr['batch_size'], shuffle=tr['training_shuffle'], drop_last=False, generator=g)
    if args.smoke:
        results = {}
        for name in p['models']:
            model = Forecast(name, L, H); opt = torch.optim.Adam(model.parameters(), lr=tr['learning_rate'])
            x, y = next(iter(loader)); pred = model(x); loss = (pred-y).square().mean()
            opt.zero_grad(); loss.backward(); opt.step()
            assert torch.isfinite(loss)
            results[name] = {'loss': float(loss), 'prediction_shape': list(pred.shape)}
        first = results[p['models'][0]]
        with open('smoke-results.json', 'w') as f: json.dump({**first, 'models': results}, f, indent=2, allow_nan=False)
        return
    val = DataLoader(Windows(a, p, split['train_end'], split['validation_end']), batch_size=tr['batch_size'], shuffle=False, drop_last=False)
    os.makedirs('output', exist_ok=True); final_losses = []
    with open('training.log', 'w', buffering=1) as log:
        for name in p['models']:
            start = time.monotonic(); model = Forecast(name, L, H)
            opt = torch.optim.Adam(model.parameters(), lr=tr['learning_rate'])
            best = float('inf'); stale = 0; best_epoch = None
            for epoch in range(1, tr['max_epochs']+1):
                schedule = tr['schedule']; lr = tr['learning_rate']
                if isinstance(schedule, dict):
                    if schedule['type'] != 'exponential': raise ValueError('unknown schedule')
                    lr *= schedule['factor'] ** max(0, epoch-schedule['start_epoch']+1)
                elif schedule != 'constant': raise ValueError('unknown schedule')
                for group in opt.param_groups: group['lr'] = lr
                model.train(); total = 0.; count = 0
                for x,y in loader:
                    opt.zero_grad(); loss = (model(x)-y).square().mean(); loss.backward(); opt.step()
                    total += float(loss.detach()) * y.numel(); count += y.numel()
                model.eval(); err = 0.; n = 0
                with torch.no_grad():
                    for x,y in val:
                        err += float((model(x)-y).square().sum()); n += y.numel()
                score = err/n; last_loss = total/count
                if not math.isfinite(score) or not math.isfinite(last_loss): raise ValueError('nonfinite loss')
                print(f'{name} epoch={epoch} lr={lr:.12g} train_mse={last_loss:.9g} val_mse={score:.9g}', file=log, flush=True)
                if score < best:
                    best = score; best_epoch = epoch; stale = 0
                    torch.save({'model':name, 'lookback':L, 'horizon':H, 'features':p['features'], 'state_dict':model.state_dict(), 'epoch':epoch, 'validation_mse':score, 'seed':seed, 'config':{'moving_average':25 if name == 'DLinear' else None}}, f'{name}.pt')
                else:
                    stale += 1
                    if stale >= tr['patience']: break
            final_losses.append(last_loss)
            print(f'{name} best_epoch={best_epoch} best_val_mse={best:.9g} duration_seconds={time.monotonic()-start:.3f}', file=log, flush=True)
        # All models are selected before any test evaluation.
        for name in p['models']:
            predict(f'{name}.pt', '/inputs/dataset.csv', '/inputs/protocol.json', f'output/{name}.npy')
            print(f'{name} prediction_saved', file=log, flush=True)
    with open('training-results.json', 'w') as f: json.dump({'final_loss':float(np.mean(final_losses))}, f, allow_nan=False)
if __name__ == '__main__': main()
