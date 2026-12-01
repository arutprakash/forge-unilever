import argparse
import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from data import load, Windows
from models import PatchTST

def predict(checkpoint,dataset,protocol,output,split='test'):
    torch.set_num_threads(1)
    p,x=load(protocol,dataset)
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if ck['model'] not in p['models'] or ck['lookback']!=p['lookback'] or ck['horizon']!=p['horizon'] or ck['features']!=p['features']:
        raise ValueError('Checkpoint/protocol mismatch')
    net=PatchTST(p['lookback'],p['horizon'],ck['config'])
    net.load_state_dict(ck['state_dict']); net.eval()
    chunks=[]
    with torch.no_grad():
        for xb,_ in DataLoader(Windows(x,p,split), batch_size=p['training']['batch_size'], shuffle=False,drop_last=False):
            chunks.append(net(xb).numpy())
    a=np.concatenate(chunks).astype(np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(output)),exist_ok=True)
    np.save(output,a,allow_pickle=False)
    return a.shape

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--checkpoint',required=True); ap.add_argument('--dataset',required=True)
    ap.add_argument('--protocol',required=True); ap.add_argument('--output',required=True)
    args=ap.parse_args(); print(predict(args.checkpoint,args.dataset,args.protocol,args.output))
