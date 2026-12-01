import argparse
import json
import sys
import numpy as np
import torch
from model import FITS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=['FITS'])
    args = parser.parse_args()
    torch.set_num_threads(1)
    checkpoint = torch.load('checkpoints/FITS.pt', map_location='cpu', weights_only=True)
    model = FITS(checkpoint['lookback'], checkpoint['horizon'], checkpoint['cutoff'])
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    for line in sys.stdin:
        request = json.loads(line)
        if request['model'] != args.model:
            raise ValueError('unexpected model')
        window = np.asarray(request['window'], dtype=np.float32)
        if window.shape != (checkpoint['lookback'], checkpoint['features']) or not np.isfinite(window).all():
            raise ValueError('invalid window')
        with torch.no_grad():
            prediction = model(torch.from_numpy(window).unsqueeze(0))[0, -checkpoint['horizon']:].numpy()
        if not np.isfinite(prediction).all():
            raise ValueError('nonfinite prediction')
        print(json.dumps({'prediction': prediction.tolist()}, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
