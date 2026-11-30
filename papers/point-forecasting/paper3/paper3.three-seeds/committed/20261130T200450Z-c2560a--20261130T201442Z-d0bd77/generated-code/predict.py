import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import argparse, json
import numpy as np
import torch
from models import load_data,make_model,predict

def main():
    ap=argparse.ArgumentParser()
    for arg in ['checkpoint','dataset','protocol','output']: ap.add_argument('--'+arg,required=True)
    a=ap.parse_args()
    with open(a.protocol) as f: p=json.load(f)
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    assert (ck['lookback'],ck['horizon'],ck['features'])==(p['lookback'],p['horizon'],p['features'])
    model=make_model(p,ck['model']); model.load_state_dict(ck['state_dict'])
    x=load_data(a.dataset,p); H=p['horizon']; starts=np.arange(p['split']['validation_end'],p['split']['test_end']-H+1)
    y=predict(model,x,starts,p['lookback'],H,p['training']['batch_size'])
    np.save(a.output,y)
if __name__=='__main__': main()
