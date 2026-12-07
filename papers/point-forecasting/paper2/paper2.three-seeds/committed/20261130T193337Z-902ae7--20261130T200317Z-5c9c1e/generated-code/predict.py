import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from data import load_data, Windows
from models import FITS

def predict(checkpoint, dataset, protocol, output):
    torch.set_num_threads(1)
    p, values=load_data(dataset, protocol)
    ck=torch.load(checkpoint, map_location='cpu', weights_only=False)
    model=FITS(p['lookback'],p['horizon'],ck['cutoff'])
    model.load_state_dict(ck['state_dict']); model.eval()
    split=p['split']; ds=Windows(values,p['lookback'],p['horizon'],split['validation_end'],split['test_end'])
    results=[]
    with torch.no_grad():
        for x,_ in DataLoader(ds,batch_size=p['training']['batch_size'],shuffle=False,drop_last=False):
            results.append(model(x)[:,-p['horizon']:].numpy())
    np.save(output,np.concatenate(results).astype(np.float32),allow_pickle=False)

if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('--checkpoint',required=True); a.add_argument('--dataset',required=True); a.add_argument('--protocol',required=True); a.add_argument('--output',required=True)
    args=a.parse_args(); predict(args.checkpoint,args.dataset,args.protocol,args.output)
