import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[key]='1'
import argparse,json
import numpy as np
import torch
from common import load_data,build_model,predict_batches

def main():
    torch.set_num_threads(1)
    a=argparse.ArgumentParser(); a.add_argument('--checkpoint',required=True); a.add_argument('--dataset',required=True); a.add_argument('--protocol',required=True); a.add_argument('--output',required=True); args=a.parse_args()
    p=json.load(open(args.protocol)); ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    assert ck['features']==p['features'] and ck['lookback']==p['lookback'] and ck['horizon']==p['horizon'] and ck['model'] in p['models']
    data,_,_=load_data(args.dataset,p,ck['mean'],ck['std'])
    model=build_model(ck['model'],ck['lookback'],ck['horizon']).double(); model.load_state_dict(ck['state_dict'])
    s=p['split']; pred=predict_batches(model,data,p['lookback'],p['horizon'],s['validation_end'],s['test_end'],p['training']['batch_size'])
    assert np.isfinite(pred).all(); np.save(args.output,pred)
if __name__=='__main__': main()
