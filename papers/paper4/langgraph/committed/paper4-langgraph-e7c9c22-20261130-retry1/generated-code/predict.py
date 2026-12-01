import argparse, json, os
import numpy as np
import torch
from data import load_data, loader
from models import TimeBase

torch.set_num_threads(1)

def generate(checkpoint, dataset, protocol, output, split='test'):
    p = json.load(open(protocol)); ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if ck['model'] not in p['models'] or ck['lookback'] != p['lookback'] or ck['horizon'] != p['horizon']:
        raise ValueError('Checkpoint and protocol mismatch')
    model = TimeBase(ck['lookback'], ck['horizon'], ck['period'], ck['rank']); model.load_state_dict(ck['state_dict']); model.eval()
    data = load_data(dataset,p,p['split']['validation_end'] if split == 'validation' else p['split']['test_end']); parts=[]
    with torch.no_grad():
        for x,_ in loader(data,p,split): parts.append(model(x)[0].numpy())
    a = np.concatenate(parts).astype(np.float32)
    if not np.isfinite(a).all(): raise ValueError('Non-finite predictions')
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True); np.save(output,a)
    print('wrote', output, a.shape)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--checkpoint', required=True); ap.add_argument('--dataset', required=True); ap.add_argument('--protocol', required=True); ap.add_argument('--output', required=True); ap.add_argument('--split', choices=['validation','test'], default='test'); a=ap.parse_args()
    generate(a.checkpoint,a.dataset,a.protocol,a.output,a.split)
