import argparse
import json
import sys
import torch
from model import ForecastModel

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=['Linear','NLinear','DLinear'])
    args = parser.parse_args()
    torch.set_num_threads(1)
    ckpt = torch.load('checkpoints/' + args.model + '.pt', map_location='cpu', weights_only=True)
    if ckpt['model'] != args.model: raise ValueError('checkpoint model mismatch')
    model = ForecastModel(args.model, ckpt['lookback'], ckpt['horizon'])
    model.load_state_dict(ckpt['state_dict']); model.eval()
    for line in sys.stdin:
        request = json.loads(line)
        if request['model'] != args.model: raise ValueError('request model mismatch')
        x = torch.tensor(request['window'], dtype=torch.float32)
        if tuple(x.shape) != (ckpt['lookback'], ckpt['features']) or not torch.isfinite(x).all():
            raise ValueError('invalid window')
        with torch.no_grad(): prediction = model(x.unsqueeze(0))[0]
        if not torch.isfinite(prediction).all(): raise ValueError('nonfinite prediction')
        print(json.dumps({'prediction':prediction.tolist()}, allow_nan=False), flush=True)

if __name__ == '__main__': main()
