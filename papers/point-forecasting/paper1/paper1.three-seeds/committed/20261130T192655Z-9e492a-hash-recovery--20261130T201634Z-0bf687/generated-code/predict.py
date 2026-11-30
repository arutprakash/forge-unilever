import argparse, json, os
import numpy as np
import torch
from torch.utils.data import DataLoader
from data import load_data, Windows
from models import Forecast

def predict(checkpoint, dataset, protocol, output):
    torch.set_num_threads(1)
    with open(protocol) as f: p = json.load(f)
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if ck['lookback'] != p['lookback'] or ck['horizon'] != p['horizon'] or ck['features'] != p['features']:
        raise ValueError('checkpoint does not match protocol')
    a = load_data(dataset, p, p['split']['test_end'])
    ds = Windows(a, p, p['split']['validation_end'], p['split']['test_end'])
    model = Forecast(ck['model'], p['lookback'], p['horizon'])
    model.load_state_dict(ck['state_dict']); model.eval()
    preds = []
    with torch.no_grad():
        for x, _ in DataLoader(ds, batch_size=p['training']['batch_size'], shuffle=False):
            preds.append(model(x).numpy())
    result = np.concatenate(preds).astype(np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    np.save(output, result, allow_pickle=False)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True); ap.add_argument('--dataset', required=True)
    ap.add_argument('--protocol', required=True); ap.add_argument('--output', required=True)
    args = ap.parse_args(); predict(args.checkpoint, args.dataset, args.protocol, args.output)
