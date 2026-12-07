import argparse
import json
import sys
import numpy as np
import torch
from model import CrossGNN

def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--model', required=True); args = parser.parse_args()
    if args.model != 'CrossGNN': raise ValueError('Unknown model')
    torch.set_num_threads(1)
    ckpt = torch.load('checkpoints/CrossGNN.pt', map_location='cpu', weights_only=True)
    model = CrossGNN(ckpt['lookback'], ckpt['horizon'], ckpt['features']); model.load_state_dict(ckpt['state_dict']); model.eval()
    for line in sys.stdin:
        request = json.loads(line)
        if request['model'] != args.model: raise ValueError('Model mismatch')
        window = np.asarray(request['window'], dtype=np.float32)
        if window.shape != (ckpt['lookback'], ckpt['features']) or not np.isfinite(window).all(): raise ValueError('Invalid window')
        with torch.no_grad(): prediction = model(torch.from_numpy(window).unsqueeze(0))[0].numpy()
        if not np.isfinite(prediction).all(): raise ValueError('Non-finite prediction')
        print(json.dumps({'prediction':prediction.tolist()}, allow_nan=False), flush=True)
if __name__ == '__main__': main()
