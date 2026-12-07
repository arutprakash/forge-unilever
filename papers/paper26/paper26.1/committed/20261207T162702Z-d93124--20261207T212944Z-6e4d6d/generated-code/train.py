import argparse, itertools, json, random, time, os
import numpy as np
import torch
from torch.utils.data import DataLoader
from data import load_data, Windows
from models import TimeEmb
from predict import predict

DATASET='/inputs/dataset.csv'
PROTOCOL='/inputs/protocol.json'

def loss_fn(pred, y, alpha):
    spectral = (torch.fft.rfft(pred, dim=1) - torch.fft.rfft(y, dim=1)).abs().mean()
    return alpha * spectral + (1-alpha) * (pred-y).square().mean()

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def main(smoke):
    torch.set_num_threads(1)
    with open(PROTOCOL) as f: p=json.load(f)
    seed_all(p['seed'])
    if p['models'] != ['TimeEmb']: raise ValueError('Unsupported model list')
    tr=p['training']; s=p['split']
    if tr['optimizer'] != 'Adam' or tr['checkpoint_selection'] != 'lowest validation MSE': raise ValueError('Unsupported training protocol')
    values,ticks=load_data(DATASET,p)
    train=Windows(values,ticks,p,'train')
    if smoke:
        loader=DataLoader(train,batch_size=min(4,len(train)),shuffle=True,drop_last=False, generator=torch.Generator().manual_seed(p['seed']))
        model=TimeEmb(p['lookback'],p['horizon'],len(p['features']),24)
        opt=torch.optim.Adam(model.parameters(),lr=tr['learning_rate'])
        x,y,slot=next(iter(loader)); pred=model(x,slot); loss=loss_fn(pred,y,0.5)
        opt.zero_grad(); loss.backward(); opt.step()
        value=float(loss.detach()); assert np.isfinite(value) and torch.isfinite(pred).all()
        with open('smoke-results.json','w') as f: json.dump({'loss':value,'prediction_shape':list(pred.shape)},f,indent=2)
        print('smoke loss',value,'shape',list(pred.shape)); return
    val=Windows(values,ticks,p,'validation')
    val_loader=DataLoader(val,batch_size=tr['batch_size'],shuffle=False,drop_last=False)
    os.makedirs('output',exist_ok=True)
    started=time.monotonic(); best=float('inf'); selected=None; final_loss=None
    with open('training.log','w',buffering=1) as log:
        def logmsg(msg): print(msg, file=log, flush=True); print(msg, flush=True)
        for m,alpha in itertools.product([6,12,24,96],[0,0.25,0.5,0.75,1]):
            model=TimeEmb(p['lookback'],p['horizon'],len(p['features']),m)
            optimizer=torch.optim.Adam(model.parameters(),lr=tr['learning_rate'])
            generator=torch.Generator().manual_seed(p['seed'])
            loader=DataLoader(train,batch_size=tr['batch_size'],shuffle=tr['training_shuffle'],drop_last=False,generator=generator)
            candidate_best=float('inf'); stale=0
            for epoch in range(1,tr['max_epochs']+1):
                sched=tr['schedule']; lr=tr['learning_rate']
                if isinstance(sched,dict):
                    if sched['type'] != 'exponential': raise ValueError('Unsupported schedule')
                    lr *= sched['factor'] ** max(0,epoch-sched['start_epoch']+1)
                elif sched != 'constant': raise ValueError('Unsupported schedule')
                for group in optimizer.param_groups: group['lr']=lr
                model.train(); total=0.; n=0
                for x,y,slot in loader:
                    optimizer.zero_grad(); pred=model(x,slot); loss=loss_fn(pred,y,alpha)
                    if not torch.isfinite(loss): raise ValueError('Non-finite loss')
                    loss.backward(); optimizer.step(); total+=loss.item()*len(x); n+=len(x)
                final_loss=total/n
                model.eval(); squared=0.; count=0
                with torch.no_grad():
                    for x,y,slot in val_loader:
                        diff=model(x,slot)-y; squared+=diff.square().sum().item(); count+=diff.numel()
                mse=squared/count
                logmsg(f'M={m} alpha={alpha} epoch={epoch} lr={lr:.12g} train_loss={final_loss:.9g} validation_mse={mse:.9g} elapsed_s={time.monotonic()-started:.3f}')
                if mse < candidate_best:
                    candidate_best=mse; stale=0
                else: stale+=1
                if mse < best:
                    best=mse; selected={'embeddings':m,'alpha':alpha,'epoch':epoch,'validation_mse':mse}
                    torch.save({'state_dict':model.state_dict(),'lookback':p['lookback'],'horizon':p['horizon'],'features':p['features'],'embeddings':m,'alpha':alpha,'epoch':epoch,'validation_mse':mse,'seed':p['seed']},'best_TimeEmb.pt')
                if stale >= tr['patience']: break
        logmsg('selected '+json.dumps(selected)+' duration_s='+str(time.monotonic()-started))
        # Test is read by predict only after all validation selection is complete.
        pred=predict('best_TimeEmb.pt',DATASET,PROTOCOL,'output/TimeEmb.npy')
        logmsg('test prediction shape '+str(pred.shape))
    with open('training-results.json','w') as f: json.dump({'final_loss':final_loss,'selected':selected,'training_seconds':time.monotonic()-started},f,indent=2,allow_nan=False)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--smoke',action='store_true'); main(ap.parse_args().smoke)
