import argparse, json, os
import numpy as np
import torch
from torch.utils.data import DataLoader
from data import load_data, Windows
from models import TimeEmb

def predict(checkpoint, dataset, protocol, output):
    torch.set_num_threads(1)
    with open(protocol) as f: p = json.load(f)
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if ck['lookback'] != p['lookback'] or ck['horizon'] != p['horizon'] or ck['features'] != p['features']:
        raise ValueError('Checkpoint does not match protocol')
    values, ticks = load_data(dataset, p)
    model = TimeEmb(p['lookback'], p['horizon'], len(p['features']), ck['embeddings'])
    model.load_state_dict(ck['state_dict']); model.eval()
    loader = DataLoader(Windows(values, ticks, p, 'test'), batch_size=p['training']['batch_size'], shuffle=False, drop_last=False)
    preds = []
    with torch.no_grad():
        for x, _, slot in loader: preds.append(model(x, slot).numpy())
    result = np.concatenate(preds).astype(np.float32)
    if not np.isfinite(result).all(): raise ValueError('Non-finite predictions')
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    np.save(output, result, allow_pickle=False)
    return result

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True); ap.add_argument('--dataset', required=True)
    ap.add_argument('--protocol', required=True); ap.add_argument('--output', required=True)
    a = ap.parse_args(); predict(a.checkpoint, a.dataset, a.protocol, a.output)
