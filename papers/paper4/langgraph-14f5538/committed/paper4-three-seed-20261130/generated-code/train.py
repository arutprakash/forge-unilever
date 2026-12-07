import argparse, json, random, time, os
import numpy as np
import torch
from torch.utils.data import DataLoader
from models import TimeBase, orthogonal_loss
from data import load_data, Windows
from predict import predict

DATASET='/inputs/dataset.csv'
PROTOCOL='/inputs/protocol.json'

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def main(smoke):
    torch.set_num_threads(1)
    with open(PROTOCOL) as f: p=json.load(f)
    seed_all(p['seed'])
    assert p['models'] == ['TimeBase']
    tr=p['training']; sp=p['split']; L=p['lookback']; H=p['horizon']
    values=load_data(DATASET,p)
    train=Windows(values,L,H,0,sp['train_end'])
    config={'lookback':L,'horizon':H,'period':24,'rank':6}
    generator=torch.Generator().manual_seed(p['seed'])
    loader=DataLoader(train,batch_size=min(tr['batch_size'],4) if smoke else tr['batch_size'],shuffle=tr['training_shuffle'],drop_last=False,generator=generator)
    if smoke:
        model=TimeBase(**config); opt=torch.optim.Adam(model.parameters(),lr=tr['learning_rate'])
        x,y=next(iter(loader)); pred,basis=model(x); loss=(pred-y).square().mean()+0.04*orthogonal_loss(basis)
        opt.zero_grad(); loss.backward(); opt.step()
        assert torch.isfinite(loss)
        with open('smoke-results.json','w') as f: json.dump({'loss':loss.item(),'prediction_shape':list(pred.shape)},f)
        print('smoke loss',loss.item(),'shape',list(pred.shape)); return
    valid=Windows(values,L,H,sp['train_end'],sp['validation_end'])
    vloader=DataLoader(valid,batch_size=tr['batch_size'],shuffle=False,drop_last=False)
    os.makedirs('output',exist_ok=True)
    best=float('inf'); chosen=None; final_loss=None
    start=time.monotonic()
    with open('training.log','w',buffering=1) as log:
        def record(s): print(s, file=log, flush=True)
        for weight in [0.0,0.04,0.08,0.12,0.16,0.20]:
            # Every trial starts independently from the active protocol seed.
            seed_all(p['seed']); generator.manual_seed(p['seed'])
            model=TimeBase(**config); opt=torch.optim.Adam(model.parameters(),lr=tr['learning_rate'])
            trial_best=float('inf'); stale=0
            for epoch in range(1,tr['max_epochs']+1):
                sched=tr['schedule']; lr=tr['learning_rate']
                if sched != 'constant':
                    if sched['type'] != 'exponential': raise ValueError('unsupported schedule')
                    lr *= sched['factor'] ** max(0,epoch-sched['start_epoch']+1)
                for group in opt.param_groups: group['lr']=lr
                model.train(); total=0.; count=0
                for x,y in loader:
                    opt.zero_grad(); pred,basis=model(x)
                    loss=(pred-y).square().mean()+weight*orthogonal_loss(basis)
                    if not torch.isfinite(loss): raise RuntimeError('nonfinite training loss')
                    loss.backward(); opt.step(); total+=loss.item()*len(x); count+=len(x)
                final_loss=total/count
                model.eval(); sse=0.; n=0
                with torch.no_grad():
                    for x,y in vloader:
                        pred,_=model(x); sse+=(pred-y).square().sum().item(); n+=y.numel()
                val=sse/n
                record(f'lambda={weight} epoch={epoch} lr={lr:.12g} train_loss={final_loss:.9g} validation_mse={val:.9g} elapsed_s={time.monotonic()-start:.3f}')
                if val < trial_best: trial_best=val; stale=0
                else: stale+=1
                if val < best:
                    best=val; chosen={'lambda_orth':weight,'epoch':epoch,'validation_mse':val}
                    torch.save({'config':config,'state_dict':model.state_dict(),'selection':chosen,'seed':p['seed']},'best_TimeBase.pt')
                if stale >= tr['patience']: break
        record(f'selected={chosen} duration_s={time.monotonic()-start:.3f}')
    assert final_loss is not None and np.isfinite(final_loss)
    with open('training-results.json','w') as f: json.dump({'final_loss':final_loss,'selection':chosen,'training_seconds':time.monotonic()-start},f)
    predict('best_TimeBase.pt',DATASET,PROTOCOL,'output/TimeBase.npy')

if __name__ == '__main__':
    a=argparse.ArgumentParser(); a.add_argument('--smoke',action='store_true'); main(a.parse_args().smoke)
