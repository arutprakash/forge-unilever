import argparse, json, random, time, os
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from data import load, Windows
from models import PatchTST
from predict import predict

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def ckpt(model,p,epoch,loss):
    return dict(model='PatchTST',lookback=p['lookback'],horizon=p['horizon'],features=p['features'],config={},state_dict=model.state_dict(),epoch=epoch,validation_mse=loss,seed=p['seed'])

def main(smoke=False):
    torch.set_num_threads(1)
    p,x=load('/inputs/protocol.json','/inputs/dataset.csv'); seed_all(p['seed'])
    assert p['models']==['PatchTST']
    tr=p['training']; train=Windows(x,p,'train')
    gen=torch.Generator().manual_seed(p['seed'])
    if smoke: train=Subset(train,range(min(2,len(train))))
    loader=DataLoader(train,batch_size=tr['batch_size'],shuffle=tr['training_shuffle'],drop_last=False,generator=gen)
    net=PatchTST(p['lookback'],p['horizon']); opt=torch.optim.Adam(net.parameters(),lr=tr['learning_rate'])
    if smoke:
        xb,yb=next(iter(loader)); out=net(xb); loss=(out-yb).square().mean(); loss.backward(); opt.step()
        assert torch.isfinite(loss)
        with open('smoke-results.json','w') as f: json.dump({'loss':loss.item(),'prediction_shape':list(out.shape)},f)
        torch.save(ckpt(net,p,0,None),'smoke-temp.pt')
        shape=predict('smoke-temp.pt','/inputs/dataset.csv','/inputs/protocol.json','smoke-prediction-temp.npy',split='train')
        assert shape[1:]==(p['horizon'],len(p['features']))
        os.remove('smoke-temp.pt'); os.remove('smoke-prediction-temp.npy')
        return
    val=DataLoader(Windows(x,p,'validation'),batch_size=tr['batch_size'],shuffle=False,drop_last=False)
    os.makedirs('output',exist_ok=True); best=float('inf'); stale=0; start=time.monotonic(); final_loss=None
    with open('training.log','w',buffering=1) as log:
        for epoch in range(1,tr['max_epochs']+1):
            sch=tr['schedule']; lr=tr['learning_rate']
            if isinstance(sch,dict):
                if sch['type']!='exponential': raise ValueError('Unknown schedule')
                lr*=sch['factor']**max(0,epoch-sch['start_epoch']+1)
            elif sch!='constant': raise ValueError('Unknown schedule')
            for group in opt.param_groups: group['lr']=lr
            net.train(); total=0.; count=0
            for xb,yb in loader:
                opt.zero_grad(set_to_none=True); out=net(xb); loss=(out-yb).square().mean(); loss.backward(); opt.step()
                total+=loss.item()*yb.numel(); count+=yb.numel()
            final_loss=total/count
            net.eval(); vs=0.; vn=0
            with torch.no_grad():
                for xb,yb in val:
                    vs+=(net(xb)-yb).square().sum().item(); vn+=yb.numel()
            v=vs/vn
            if not np.isfinite(v) or not np.isfinite(final_loss): raise ValueError('Nonfinite loss')
            print(f'epoch={epoch} lr={lr:.12g} train_mse={final_loss:.9g} validation_mse={v:.9g} elapsed_seconds={time.monotonic()-start:.3f}',file=log)
            if v<best:
                best=v; stale=0; torch.save(ckpt(net,p,epoch,v),'best-PatchTST.pt')
            else:
                stale+=1
                if stale>=tr['patience']: break
        selected=torch.load('best-PatchTST.pt',map_location='cpu',weights_only=False)
        print(f'selected_epoch={selected["epoch"]} validation_mse={best:.9g} training_seconds={time.monotonic()-start:.3f}',file=log)
        predict('best-PatchTST.pt','/inputs/dataset.csv','/inputs/protocol.json','output/PatchTST.npy')
    with open('training-results.json','w') as f: json.dump({'final_loss':final_loss},f,allow_nan=False)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--smoke',action='store_true'); main(ap.parse_args().smoke)
