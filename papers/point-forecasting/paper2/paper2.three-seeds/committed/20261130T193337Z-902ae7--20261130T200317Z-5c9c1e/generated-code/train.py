import argparse, json, random, time, os, copy
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from data import load_data, Windows
from models import FITS
from predict import predict

DATA='/inputs/dataset.csv'; PROTOCOL='/inputs/protocol.json'
def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def lr_for(training, epoch):
    schedule=training['schedule']; base=training['learning_rate']
    if schedule=='constant': return base
    if isinstance(schedule,dict) and schedule['type']=='exponential':
        return base*schedule['factor']**max(0,epoch-schedule['start_epoch']+1)
    raise ValueError('Unsupported schedule')

def loss(model,x,y,mode):
    out=model(x)
    if mode=='forecast': return ((out[:,-y.shape[1]:]-y)**2).mean()
    return ((out-torch.cat([x,y],dim=1))**2).mean()

def validation(model, loader, horizon):
    model.eval(); total=0.; count=0
    with torch.no_grad():
        for x,y in loader:
            d=model(x)[:,-horizon:]-y
            total+=(d*d).sum().item(); count+=d.numel()
    return total/count

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--smoke',action='store_true'); args=parser.parse_args()
    torch.set_num_threads(1)
    p,values=load_data(DATA,PROTOCOL); seed_all(p['seed'])
    assert p['models']==['FITS'] and p['training']['optimizer']=='Adam'
    l=p['lookback']; h=p['horizon']; s=p['split']; t=p['training']
    train=Windows(values,l,h,l,s['train_end'])
    if args.smoke:
        loader=DataLoader(Subset(train,range(min(4,len(train)))),batch_size=4,shuffle=False)
        x,y=next(iter(loader)); model=FITS(l,h,min(l//2, max(1,round(l/24)*2)))
        opt=torch.optim.Adam(model.parameters(),lr=t['learning_rate']); opt.zero_grad()
        output=model(x)[:,-h:]; v=((output-y)**2).mean(); v.backward(); opt.step()
        with open('smoke-results.json','w') as f: json.dump({'loss':float(v.item()),'prediction_shape':list(output.shape)},f,allow_nan=False)
        print('smoke loss',v.item(),'shape',list(output.shape)); return
    val=Windows(values,l,h,s['train_end'],s['validation_end'])
    gen=torch.Generator(); gen.manual_seed(p['seed'])
    train_loader=DataLoader(train,batch_size=t['batch_size'],shuffle=t['training_shuffle'],drop_last=False,generator=gen)
    val_loader=DataLoader(val,batch_size=t['batch_size'],shuffle=False,drop_last=False)
    os.makedirs('output',exist_ok=True)
    # The hourly series' daily harmonic base is 1/24 cycles per sample.
    cutoffs=sorted(set(min(l//2,max(1,round(l*k/24))) for k in (2,3,4,5,6)))
    best=float('inf'); best_final=None; start=time.monotonic()
    with open('training.log','w', buffering=1) as log:
        def logline(x): print(x,file=log,flush=True)
        for cutoff in cutoffs:
            for mode in ('forecast','backcast_forecast'):
                model=FITS(l,h,cutoff); opt=torch.optim.Adam(model.parameters(),lr=t['learning_rate'])
                candidate_best=float('inf'); stale=0; candidate_start=time.monotonic()
                for epoch in range(1,t['max_epochs']+1):
                    lr=lr_for(t,epoch)
                    for group in opt.param_groups: group['lr']=lr
                    model.train(); total=0.; count=0
                    for x,y in train_loader:
                        opt.zero_grad(); v=loss(model,x,y,mode); v.backward(); opt.step()
                        total+=v.item()*x.shape[0]; count+=x.shape[0]
                    train_loss=total/count; score=validation(model,val_loader,h)
                    logline(f'cutoff={cutoff} mode={mode} epoch={epoch} lr={lr:.12g} train_loss={train_loss:.10g} validation_mse={score:.10g} elapsed_seconds={time.monotonic()-candidate_start:.3f}')
                    if not np.isfinite(score) or not np.isfinite(train_loss): raise ValueError('non-finite loss')
                    if score < candidate_best:
                        candidate_best=score; stale=0
                    else: stale+=1
                    if score < best:
                        best=score; best_final=train_loss
                        torch.save({'state_dict':copy.deepcopy(model.state_dict()),'cutoff':cutoff,'supervision':mode,'epoch':epoch,'validation_mse':score,'seed':p['seed'],'lookback':l,'horizon':h},'FITS-best.pt')
                    if stale>=t['patience']: break
        ck=torch.load('FITS-best.pt',map_location='cpu',weights_only=False)
        logline(f"selected cutoff={ck['cutoff']} mode={ck['supervision']} epoch={ck['epoch']} validation_mse={best:.10g} training_seconds={time.monotonic()-start:.3f}")
    with open('training-results.json','w') as f: json.dump({'final_loss':float(best_final),'validation_mse':best,'selected_epoch':ck['epoch'],'cutoff':ck['cutoff'],'supervision':ck['supervision'],'training_seconds':time.monotonic()-start},f,allow_nan=False)
    predict('FITS-best.pt',DATA,PROTOCOL,'output/FITS.npy')

if __name__=='__main__': main()
