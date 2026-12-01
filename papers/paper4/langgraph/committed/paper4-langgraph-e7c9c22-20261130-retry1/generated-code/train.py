import argparse, json, os, random, time
import numpy as np
import torch
from data import load_data, loader
from models import TimeBase, orthogonal_loss

torch.set_num_threads(1)

def seed(n):
    random.seed(n); np.random.seed(n); torch.manual_seed(n)

def lr_for_epoch(base, schedule, epoch):
    if schedule == 'constant' or (isinstance(schedule, dict) and schedule['type'] == 'constant'):
        return base
    if isinstance(schedule, dict) and schedule['type'] == 'exponential':
        return base * schedule['factor'] ** max(0, epoch - schedule['start_epoch'] + 1)
    raise ValueError('Unsupported schedule')

def mse(model, batches):
    model.eval(); total = 0.; count = 0
    with torch.no_grad():
        for x, y in batches:
            pred, _ = model(x)
            total += (pred-y).square().sum().item(); count += y.numel()
    return total / count

def save(path, model, p, epoch, val, lam):
    torch.save({'model': 'TimeBase', 'state_dict': model.state_dict(), 'lookback': p['lookback'], 'horizon': p['horizon'], 'period': 24, 'rank': 6, 'lambda_orth': lam, 'epoch': epoch, 'validation_mse': val}, path)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--smoke', action='store_true'); ap.add_argument('--dataset', default='/inputs/dataset.csv'); ap.add_argument('--protocol', default='/inputs/protocol.json'); args = ap.parse_args()
    p = json.load(open(args.protocol)); assert p['models'] == ['TimeBase']
    tr = p['training']; seed(p['seed']); data = load_data(args.dataset, p, p['split']['train_end'] if args.smoke else p['split']['validation_end'])
    train = loader(data, p, 'train', shuffle=tr['training_shuffle'])
    if args.smoke:
        model = TimeBase(p['lookback'], p['horizon']); opt = torch.optim.Adam(model.parameters(), lr=tr['learning_rate'])
        x, y = next(iter(train)); x, y = x[:2], y[:2]
        pred, basis = model(x); loss = (pred-y).square().mean() + 0.04 * orthogonal_loss(basis)
        loss.backward(); opt.step()
        assert torch.isfinite(loss) and torch.isfinite(pred).all()
        json.dump({'loss': float(loss.detach()), 'prediction_shape': list(pred.shape)}, open('smoke-results.json', 'w'), indent=2)
        save('smoke-checkpoint.pt', model, p, 1, 0., 0.04)
        print('smoke loss', float(loss.detach()), 'shape', list(pred.shape)); return
    val = loader(data, p, 'validation'); os.makedirs('output', exist_ok=True)
    best_global = float('inf'); begin = time.monotonic(); final_loss = None
    with open('training.log', 'w', buffering=1) as log:
        def report(s): print(s, file=log, flush=True)
        for lam in [0.00, 0.04, 0.08, 0.12, 0.16, 0.20]:
            seed(p['seed']); model = TimeBase(p['lookback'], p['horizon']); opt = torch.optim.Adam(model.parameters(), lr=tr['learning_rate'])
            best = float('inf'); stale = 0
            for epoch in range(1, tr['max_epochs']+1):
                lr = lr_for_epoch(tr['learning_rate'], tr['schedule'], epoch)
                for group in opt.param_groups: group['lr'] = lr
                model.train(); loss_sum = 0.; n = 0; t0 = time.monotonic()
                for x,y in train:
                    opt.zero_grad(); pred,basis = model(x)
                    loss = (pred-y).square().mean() + lam * orthogonal_loss(basis)
                    if not torch.isfinite(loss): raise ValueError('Non-finite training loss')
                    loss.backward(); opt.step(); loss_sum += loss.item()*len(x); n += len(x)
                final_loss = loss_sum/n; score = mse(model,val)
                if not np.isfinite(score): raise ValueError('Non-finite validation loss')
                report(f'lambda={lam:.2f} epoch={epoch} lr={lr:.12g} train_loss={final_loss:.9g} validation_mse={score:.9g} seconds={time.monotonic()-t0:.3f}')
                if score < best:
                    best = score; stale = 0
                    if score < best_global:
                        best_global = score; save('best_TimeBase.pt', model, p, epoch, score, lam)
                else:
                    stale += 1
                    if stale >= tr['patience']: break
        chosen = torch.load('best_TimeBase.pt', map_location='cpu', weights_only=False)
        report(f"selected lambda={chosen['lambda_orth']} epoch={chosen['epoch']} validation_mse={chosen['validation_mse']:.9g} duration_seconds={time.monotonic()-begin:.3f}")
    from predict import generate
    generate('best_TimeBase.pt', args.dataset, args.protocol, 'output/TimeBase.npy', 'test')
    json.dump({'final_loss': float(final_loss), 'selected_epoch': chosen['epoch'], 'selected_lambda': chosen['lambda_orth'], 'validation_mse': chosen['validation_mse'], 'duration_seconds': time.monotonic()-begin}, open('training-results.json','w'), indent=2, allow_nan=False)

if __name__ == '__main__': main()
