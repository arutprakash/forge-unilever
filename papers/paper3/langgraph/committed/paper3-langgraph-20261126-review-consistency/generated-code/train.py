import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse, json, time, random
from pathlib import Path
import numpy as np
import torch
from scipy.linalg import lstsq
from common import load_data, windows, predict_batches, build_model

torch.set_num_threads(1)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--smoke',action='store_true'); args=ap.parse_args()
    p=json.load(open('/inputs/protocol.json')); seed=p['seed']
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    data,mean,std=load_data('/inputs/dataset.csv',p,limit=p['split']['train_end'] if args.smoke else None)
    L,H=p['lookback'],p['horizon']; split=p['split']; n=len(p['features'])
    if args.smoke:
        model=build_model('OLS', L,H).double(); model.train()
        x,y=next(iter(windows(data,L,H,L,min(split['train_end']-H+1,L+4),4)))
        optimizer=torch.optim.SGD(model.parameters(),lr=p['training']['learning_rate'])
        optimizer.zero_grad(); pred=model(x); loss=torch.mean((pred-y)**2); loss.backward(); optimizer.step()
        assert torch.isfinite(loss) and torch.isfinite(pred).all()
        json.dump({'loss':float(loss.detach()),'prediction_shape':list(pred.shape)},open('smoke-results.json','w'),indent=2)
        print('smoke loss',float(loss.detach()),'shape',list(pred.shape)); return
    import sys
    class Tee:
        def __init__(self, stream, file): self.stream, self.file = stream, file
        def write(self, text): self.stream.write(text); self.file.write(text); self.file.flush()
        def flush(self): self.stream.flush(); self.file.flush()
    sys.stdout=Tee(sys.stdout,open('training.log','w',buffering=1))
    assert p['training']['optimizer']=='OLS' and p['training']['schedule']=='constant'
    Path('output').mkdir(exist_ok=True); results={}; final_loss=None
    for name in p['models']:
        assert name in ('OLS','OLS_IN')
        start=time.monotonic(); print('model',name,'closed form fit',flush=True)
        # Each channel-window is one observation, and the same coefficients are shared.
        count=split['train_end']-H-L+1
        X=np.empty((count*n,L+1),dtype=np.float64); Y=np.empty((count*n,H),dtype=np.float64)
        row=0
        for xb,yb in windows(data,L,H,L,split['train_end']-H+1,128):
            x=xb.numpy().transpose(0,2,1).reshape(-1,L).astype(np.float64)
            y=yb.numpy().transpose(0,2,1).reshape(-1,H).astype(np.float64)
            if name=='OLS_IN':
                mu=x.mean(axis=1,keepdims=True); sig=x.std(axis=1,keepdims=True)+1e-5
                X[row:row+len(x),:L]=x-mu; X[row:row+len(x),L:]=sig
                Y[row:row+len(x)]=y-mu
            else:
                X[row:row+len(x),:L]=x; X[row:row+len(x),L]=1; Y[row:row+len(x)]=y
            row+=len(x)
        assert row==count*n
        coef,_,rank,_=lstsq(X,Y,lapack_driver='gelsd',check_finite=False,overwrite_a=True,overwrite_b=True)
        del X,Y
        model=build_model(name,L,H).double()
        with torch.no_grad():
            model.linear.weight.copy_(torch.from_numpy(coef[:L].T.copy()))
            model.linear.bias.copy_(torch.from_numpy(coef[L].copy()))
        val_pred,val_true=predict_batches(model,data,L,H,split['train_end'],split['validation_end'],p['training']['batch_size'],True)
        val_loss=float(np.mean((val_pred-val_true)**2)); assert np.isfinite(val_loss)
        checkpoint={'model':name,'lookback':L,'horizon':H,'features':p['features'],'state_dict':model.state_dict(),'mean':mean,'std':std,'validation_mse':val_loss,'selection':'sole closed-form fit'}
        torch.save(checkpoint,name+'.pt')
        print('selected closed-form fit validation_mse',val_loss,'rank',rank,'learning_rate n/a (OLS)',flush=True)
        # The sole fitted checkpoint is selected before the test windows are constructed.
        ckpt=torch.load(name+'.pt',map_location='cpu',weights_only=False); model.load_state_dict(ckpt['state_dict'])
        pred,target=predict_batches(model,data,L,H,split['validation_end'],split['test_end'],p['training']['batch_size'],True)
        np.save('output/'+name+'.npy',pred)
        final_loss=float(np.mean((pred-target)**2)); mae=float(np.mean(np.abs(pred-target)))
        duration=time.monotonic()-start
        results[name]={'validation_mse':val_loss,'selected_epoch':None,'test_mse':final_loss,'test_mae':mae,'duration_seconds':duration,'rank':int(rank)}
        print('model',name,'duration_seconds',duration,'test_mse',final_loss,'test_mae',mae,'shape',pred.shape,flush=True)
    json.dump({'final_loss':final_loss,'models':results},open('training-results.json','w'),indent=2,allow_nan=False)
if __name__=='__main__': main()
