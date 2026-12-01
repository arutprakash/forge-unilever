import argparse, json
import numpy as np
import torch
from torch.utils.data import DataLoader
from data import load_data, Windows
from models import TimeBase

def predict(checkpoint, dataset, protocol, output):
    torch.set_num_threads(1)
    with open(protocol) as f: p = json.load(f)
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    m = TimeBase(**ck['config']); m.load_state_dict(ck['state_dict']); m.eval()
    values = load_data(dataset, p)
    split = p['split']
    ds = Windows(values, p['lookback'], p['horizon'], split['validation_end'], split['test_end'])
    predictions = []
    with torch.no_grad():
        for x, _ in DataLoader(ds, batch_size=p['training']['batch_size'], shuffle=False, drop_last=False):
            predictions.append(m(x)[0].numpy())
    np.save(output, np.concatenate(predictions).astype(np.float32))

if __name__ == '__main__':
    a=argparse.ArgumentParser(); a.add_argument('--checkpoint', required=True); a.add_argument('--dataset', required=True); a.add_argument('--protocol', required=True); a.add_argument('--output', required=True)
    args=a.parse_args(); predict(args.checkpoint, args.dataset, args.protocol, args.output)
