import argparse
import json
import sys
import numpy as np
import torch
from model import ITransformer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=['iTransformer'])
    args = parser.parse_args()
    torch.set_num_threads(1)
    checkpoint = torch.load('checkpoints/' + args.model + '.pt', map_location='cpu', weights_only=True)
    if checkpoint['model'] != args.model: raise ValueError('Checkpoint model mismatch')
    model = ITransformer(checkpoint['lookback'], checkpoint['horizon'])
    model.load_state_dict(checkpoint['state_dict']); model.eval()
    for line in sys.stdin:
        request = json.loads(line)
        if request['model'] != args.model: raise ValueError('Requested model mismatch')
        window = np.asarray(request['window'], dtype=np.float32)
        if window.shape != (checkpoint['lookback'], checkpoint['features']) or not np.isfinite(window).all():
            raise ValueError('Invalid window')
        with torch.no_grad():
            prediction = model(torch.from_numpy(window).unsqueeze(0))[0].numpy()
        if not np.isfinite(prediction).all(): raise ValueError('Nonfinite prediction')
        print(json.dumps({'prediction': prediction.tolist()}, allow_nan=False), flush=True)


if __name__ == '__main__': main()
