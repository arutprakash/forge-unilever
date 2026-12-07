import argparse
import json
import sys
import numpy as np
import torch
from model import forecast


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=['OLS'])
    args = parser.parse_args()
    checkpoint = torch.load('checkpoints/OLS.pt', map_location='cpu', weights_only=True)
    weights = checkpoint['weights'].numpy()
    bias = checkpoint['bias'].numpy()
    for line in sys.stdin:
        request = json.loads(line)
        if request['model'] != args.model:
            raise ValueError('model mismatch')
        prediction = forecast(request['window'], weights, bias)
        if not np.isfinite(prediction).all():
            raise ValueError('non-finite prediction')
        print(json.dumps({'prediction': prediction.tolist()}, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
