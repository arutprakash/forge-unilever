import argparse
import json
import sys
import torch
from model import TimeMixer

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model',required=True); args=ap.parse_args()
    if args.model != 'TimeMixer': raise ValueError('unknown model')
    torch.set_num_threads(1)
    ck=torch.load('checkpoints/'+args.model+'.pt',map_location='cpu',weights_only=True)
    model=TimeMixer(ck['lookback'],ck['horizon'],ck['features']); model.load_state_dict(ck['state_dict']); model.eval()
    for line in sys.stdin:
        request=json.loads(line)
        if request['model'] != args.model: raise ValueError('model mismatch')
        x=torch.tensor(request['window'],dtype=torch.float32)
        if tuple(x.shape)!=(ck['lookback'],ck['features']) or not torch.isfinite(x).all(): raise ValueError('invalid window')
        with torch.no_grad(): y=model(x.unsqueeze(0))[0]
        if not torch.isfinite(y).all(): raise ValueError('nonfinite prediction')
        print(json.dumps({'prediction':y.tolist()},allow_nan=False),flush=True)
if __name__ == '__main__': main()
