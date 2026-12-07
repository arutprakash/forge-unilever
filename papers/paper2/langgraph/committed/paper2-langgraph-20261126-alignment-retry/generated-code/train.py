import argparse, json, os, random, time
import numpy as np
import torch
from torch.utils.data import DataLoader
from common import load_data, Windows
from models import FITS
from predict import predict

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--smoke',action='store_true'); a=parser.parse_args()
    torch.set_num_threads(1)
    p,x=load_data('/inputs/dataset.csv','/inputs/protocol.json')
    seed=p['seed']; torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    L=p['lookback']; H=p['horizon']; s=p['split']; tr=p['training']
    assert p['models']==['FITS'] and tr['optimizer']=='Adam'
    train=Windows(x,L,H,L,s['train_end'])
    if a.smoke:
        model=FITS(L,H,min(L//2, max(1,round(L/24*2))))
        opt=torch.optim.Adam(model.parameters(),lr=tr['learning_rate'])
        xx,yy=next(iter(DataLoader(train,batch_size=min(4,tr['batch_size']),shuffle=False)))
        pred=model(xx)[:,-H:]; loss=(pred-yy).square().mean(); loss.backward(); opt.step()
        assert torch.isfinite(loss) and torch.isfinite(pred).all()
        with open('smoke-results.json','w') as f: json.dump({'loss':loss.item(),'prediction_shape':list(pred.shape)},f)
        return
    val=Windows(x,L,H,s['train_end'],s['validation_end'])
    vloader=DataLoader(val,batch_size=tr['batch_size'],shuffle=False,drop_last=False)
    os.makedirs('output',exist_ok=True); best=float('inf'); final_loss=None
    # Daily harmonic cutoffs, adapted to the protocol's fixed lookback.
    cutoffs=sorted(set(min(L//2,max(1,round(L/24*n))) for n in [2,3,4,5,6]))
    log=open('training.log','w',buffering=1)
    for cutoff in cutoffs:
        for supervision in ['forecast','joint']:
            start=time.time(); torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
            model=FITS(L,H,cutoff); opt=torch.optim.Adam(model.parameters(),lr=tr['learning_rate'])
            loader=DataLoader(train,batch_size=tr['batch_size'],shuffle=tr['training_shuffle'],drop_last=False)
            local=float('inf'); wait=0
            for epoch in range(1,tr['max_epochs']+1):
                sched=tr['schedule']; lr=tr['learning_rate'] if sched=='constant' else tr['learning_rate']*sched['factor']**max(0,epoch-sched['start_epoch']+1)
                for group in opt.param_groups: group['lr']=lr
                model.train(); total=0.; count=0
                for xx,yy in loader:
                    opt.zero_grad(); pred=model(xx)
                    loss=(pred[:,-H:]-yy).square().mean() if supervision=='forecast' else (pred-torch.cat((xx,yy),dim=1)).square().mean()
                    loss.backward(); opt.step(); total+=loss.item()*len(xx); count+=len(xx)
                final_loss=total/count
                model.eval(); vtotal=0.; n=0
                with torch.no_grad():
                    for xx,yy in vloader:
                        diff=model(xx)[:,-H:]-yy; vtotal+=diff.square().sum().item(); n+=diff.numel()
                score=vtotal/n
                if not np.isfinite(score) or not np.isfinite(final_loss): raise ValueError('Nonfinite loss')
                print(json.dumps({'cutoff':cutoff,'supervision':supervision,'epoch':epoch,'lr':lr,'train_loss':final_loss,'validation_mse':score,'elapsed_seconds':time.time()-start}),file=log)
                if score<best:
                    best=score
                    torch.save({'state_dict':model.state_dict(),'cutoff':cutoff,'supervision':supervision,'epoch':epoch,'validation_mse':score,'lookback':L,'horizon':H,'features':p['features']},'FITS-best.pt')
                if score<local: local=score; wait=0
                else: wait+=1
                if wait>=tr['patience']: break
    log.close()
    predict('FITS-best.pt','/inputs/dataset.csv','/inputs/protocol.json','output/FITS.npy')
    with open('training-results.json','w') as f: json.dump({'final_loss':final_loss},f)

if __name__=='__main__': main()
