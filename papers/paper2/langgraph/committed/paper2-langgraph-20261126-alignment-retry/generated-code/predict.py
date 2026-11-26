import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from common import load_data, Windows
from models import FITS

def predict(checkpoint, dataset, protocol, output):
    torch.set_num_threads(1)
    p,x=load_data(dataset,protocol)
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert ck['features']==p['features'] and ck['lookback']==p['lookback'] and ck['horizon']==p['horizon']
    model=FITS(ck['lookback'],ck['horizon'],ck['cutoff'])
    model.load_state_dict(ck['state_dict']); model.eval()
    s=p['split']; ds=Windows(x,p['lookback'],p['horizon'],s['validation_end'],s['test_end'])
    results=[]
    with torch.no_grad():
        for a,_ in DataLoader(ds,batch_size=p['training']['batch_size'],shuffle=False,drop_last=False):
            results.append(model(a)[:,-p['horizon']:].numpy())
    np.save(output,np.concatenate(results).astype(np.float32))

if __name__=='__main__':
    a=argparse.ArgumentParser()
    for name in ['checkpoint','dataset','protocol','output']: a.add_argument('--'+name,required=True)
    predict(**vars(a.parse_args()))
