import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import argparse, json, random, time
import numpy as np
import torch
from scipy.linalg import lstsq
from models import load_data, windows, predict, make_model

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--smoke',action='store_true'); args=ap.parse_args()
    with open('/inputs/protocol.json') as f: p=json.load(f)
    seed=p['seed']; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(1)
    generator=torch.Generator().manual_seed(seed)
    L=p['lookback']; H=p['horizon']; C=len(p['features']); tr=p['split']['train_end']; ve=p['split']['validation_end']; te=p['split']['test_end']; batch=p['training']['batch_size']
    assert p['training']['optimizer']=='OLS' and p['models']==['OLS','OLS_IN']
    x=load_data('/inputs/dataset.csv',p)
    if args.smoke:
        # An SGD step is solely an interface smoke test; actual fitting is SVD.
        idx=torch.randperm(tr-L-H+1,generator=generator)[:min(4,tr-L-H+1)].numpy()+L
        xb=torch.from_numpy(x[idx[:,None]-L+np.arange(L)])
        yb=torch.from_numpy(x[idx[:,None]+np.arange(H)])
        losses=[]
        for name in p['models']:
            model=make_model(p,name); opt=torch.optim.SGD(model.parameters(),lr=p['training']['learning_rate'])
            pred=model(xb); loss=((pred-yb)**2).mean(); opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss))
            assert torch.isfinite(loss)
        with open('smoke-results.json','w') as f: json.dump({'loss':losses[-1],'prediction_shape':list(pred.shape)},f)
        print('smoke',losses,list(pred.shape)); return
    os.makedirs('output',exist_ok=True); os.makedirs('checkpoints',exist_ok=True)
    starts=np.arange(L,tr-H+1); val=np.arange(tr,ve-H+1)
    final_loss=None
    with open('training.log','w', buffering=1) as log:
        for name in p['models']:
            t=time.monotonic(); model=make_model(p,name)
            # Separate channel-specific least squares; one SVD with all horizon targets.
            for c in range(C):
                X,Y=windows(x,starts,L,H,c)
                if name=='OLS_IN':
                    mu=X.mean(axis=1,keepdims=True); sigma=X.std(axis=1,keepdims=True)+1e-8
                    design=np.concatenate([X-mu,sigma],axis=1); target=Y-mu
                else:
                    design=np.concatenate([X,np.ones((len(X),1))],axis=1); target=Y
                coef,_,rank,_=lstsq(design,target,lapack_driver='gelsd',check_finite=False)
                with torch.no_grad():
                    model.weight[c].copy_(torch.from_numpy(coef[:-1])); model.bias[c].copy_(torch.from_numpy(coef[-1]))
                print(f'{name} channel={c} rank={rank}',file=log,flush=True)
            pred=predict(model,x,val,L,H,batch)
            target=x[val[:,None]+np.arange(H)]
            loss=float(np.mean((pred-target)**2)); assert np.isfinite(loss)
            ck={'model':name,'state_dict':model.state_dict(),'lookback':L,'horizon':H,'features':p['features'],'seed':seed,'validation_mse':loss,'selection':'single closed-form fit'}
            path=f'checkpoints/{name}.pt'; torch.save(ck,path)
            print(f'{name} fit=closed_form epoch=none lr=not_applicable validation_mse={loss:.12g} duration_seconds={time.monotonic()-t:.3f}',file=log,flush=True)
            # Test is accessed only after this model's sole fit is selected on validation.
            test=np.arange(ve,te-H+1); forecast=predict(model,x,test,L,H,batch)
            np.save(f'output/{name}.npy',forecast)
            print(f'{name} output_shape={forecast.shape}',file=log,flush=True)
            final_loss=loss
    with open('training-results.json','w') as f: json.dump({'final_loss':final_loss},f)
if __name__=='__main__': main()
