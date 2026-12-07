import argparse
import json
import os
import random
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression
from model import windows_for_channel

SOLVER = 'scikit-learn LinearRegression (dense SVD least squares, fit_intercept=True, no regularization)'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=['OLS'])
    args = parser.parse_args()
    with open('/inputs/protocol.json') as f:
        p = json.load(f)
    with open('/inputs/contract.json') as f:
        contract = json.load(f)
    if args.model not in p['models'] or args.model not in contract['protocol']['models']:
        raise ValueError('model not in contract')
    seed = int(p['seed'])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    lookback, horizon = p['lookback'], p['horizon']
    tr, end = p['split']['train_end'], p['split']['validation_end']
    data = pd.read_csv('/inputs/dataset.csv', usecols=p['features'])[p['features']].to_numpy(dtype=np.float64)
    if len(data) < end or not np.isfinite(data[:end]).all():
        raise ValueError('missing or non-finite development data')
    data = data[:end]
    mean = data[:tr].mean(axis=0)
    std = data[:tr].std(axis=0, ddof=0)
    std[std == 0] = 1.0
    data = (data - mean) / std
    weights, biases = [], []
    sum_squared, elements = 0.0, 0
    n_train = n_val = None
    for channel in range(data.shape[1]):
        x, y = windows_for_channel(data[:, channel], lookback, horizon, 0, tr)
        vx, vy = windows_for_channel(data[:, channel], lookback, horizon, tr, end)
        n_train, n_val = len(x), len(vx)
        fit = LinearRegression().fit(x, y)
        weights.append(fit.coef_)
        biases.append(fit.intercept_)
        for i in range(0, len(vx), 128):
            difference = fit.predict(vx[i:i+128]) - vy[i:i+128]
            sum_squared += float(np.sum(difference * difference))
            elements += difference.size
    score = sum_squared / elements
    if not np.isfinite(score):
        raise ValueError('non-finite validation score')
    checkpoint = 'checkpoints/OLS.pt'
    os.makedirs('checkpoints', exist_ok=True)
    metadata = {'model': args.model, 'seed': seed, 'solver': SOLVER, 'validation_mse': score, 'checkpoint': checkpoint}
    torch.save({'weights': torch.from_numpy(np.stack(weights)), 'bias': torch.from_numpy(np.stack(biases)), 'metadata': metadata}, checkpoint)
    evidence_path = 'training-evidence.json'
    if os.path.exists(evidence_path):
        with open(evidence_path) as f:
            existing = json.load(f)['models']
    else:
        existing = []
    entries = {entry['model']: entry for entry in existing}
    entries[args.model] = metadata
    with open(evidence_path, 'w') as f:
        json.dump({'models': [entries[m] for m in p['models'] if m in entries]}, f, indent=2, allow_nan=False)
    print(json.dumps({'event': 'solver', 'model': args.model, 'seed': seed, 'solver': SOLVER, 'validation_mse': score, 'train_windows': n_train, 'validation_windows': n_val}, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
