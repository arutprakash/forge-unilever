import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from data import load_data, load_protocol, Windows
from models import Forecast

def predict(model, loader):
    model.eval()
    out = []
    with torch.no_grad():
        for x, _ in loader:
            out.append(model(x).cpu().numpy())
    return np.concatenate(out, axis=0)

def main():
    a = argparse.ArgumentParser()
    a.add_argument('--checkpoint', required=True)
    a.add_argument('--dataset', default='/inputs/dataset.csv')
    a.add_argument('--protocol', default='/inputs/protocol.json')
    a.add_argument('--output', required=True)
    args = a.parse_args()
    torch.set_num_threads(1)
    p = load_protocol(args.protocol)
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if ckpt['lookback'] != p['lookback'] or ckpt['horizon'] != p['horizon'] or ckpt['features'] != p['features'] or ckpt['model'] not in p['models']:
        raise ValueError('checkpoint and protocol do not match')
    model = Forecast(ckpt['model'], p['lookback'], p['horizon'])
    model.load_state_dict(ckpt['state_dict'])
    data = load_data(p, args.dataset)
    ds = Windows(data, p['lookback'], p['horizon'], p['split']['validation_end'], p['split']['test_end'])
    np.save(args.output, predict(model, DataLoader(ds, batch_size=p['training']['batch_size'], shuffle=False, drop_last=False)))
if __name__ == '__main__': main()
