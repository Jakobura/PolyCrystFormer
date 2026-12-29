"""Reproducible synthetic benchmarks and frozen-backbone P3HT adaptation."""
from pathlib import Path
import json, time
import numpy as np
import pandas as pd
import torch
from scipy.optimize import least_squares
from polycryst import *
ROOT=Path(__file__).resolve().parent
RESULT=ROOT/'results'; CKPT=ROOT/'checkpoints'
SEEDS=[17,42,73]
CONFIGS={
 'PointwisePINN':dict(physics_bias=False,prior=True,weight=.01),
 'Transformer':dict(physics_bias=False,prior=False,weight=0.),
 'PriorTransformer':dict(physics_bias=False,prior=True,weight=0.),
 'PolyCrystFormer':dict(physics_bias=True,prior=True,weight=.01),
 'Poly_no_bias':dict(physics_bias=False,prior=True,weight=.01),
 'Poly_no_residual':dict(physics_bias=True,prior=True,weight=0.)
}
def fit_synthetic(epochs=45, only=None):
    torch.set_num_threads(2)
    train=make_synthetic(192,101); val=make_synthetic(48,202)
    tests={'ID':make_synthetic(64,303),'OOD':make_synthetic(64,404,'ood')}
    rows=[]; history=[]
    for split,(x,y,_) in tests.items():
        if only is not None: continue
        rows.append(dict(model='Nominal kinetics',seed=-1,split=split,**metrics(y,prior_prediction(x))))
    for name,cfg in CONFIGS.items():
        if only is not None and name not in only: continue
        for seed in SEEDS:
            seed_all(seed)
            model=PointwisePINN() if name=='PointwisePINN' else PolyCrystFormer(physics_bias=cfg['physics_bias'],prior=cfg['prior'])
            opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=1e-4)
            best=float('inf'); state=None
            for ep in range(epochs):
                model.train()
                for idx in torch.randperm(len(train[0])).split(48):
                    loss,_,_=loss_fn(model,train[0][idx],train[1][idx],cfg['weight'])
                    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
                model.eval()
                with torch.no_grad():
                    vp,_=model(val[0]); vl=(vp-val[1]).square().mean().item()
                if ep%5==0 or ep==epochs-1: history.append(dict(model=name,seed=seed,epoch=ep+1,val_MSE=vl))
                if vl<best:
                    best=vl; state={k:v.detach().clone() for k,v in model.state_dict().items()}
            model.load_state_dict(state); model.eval()
            torch.save(dict(state=state,config=cfg,seed=seed,validation_mse=best),CKPT/f'{name}_{seed}.pt')
            for split,(x,y,_) in tests.items():
                with torch.no_grad(): p,h=model(x)
                rows.append(dict(model=name,seed=seed,split=split,**metrics(y,p),
                                hazard_prior_RMSE=float((h-nominal_hazard(x)).square().mean().sqrt())))
            print(name,seed,'val',round(best,6), flush=True)
    df=pd.DataFrame(rows); hist=pd.DataFrame(history)
    if only is not None:
        old=pd.read_csv(RESULT/'synthetic_metrics.csv'); oldhist=pd.read_csv(RESULT/'training_history.csv')
        df=pd.concat([old[~old.model.isin(only)],df],ignore_index=True)
        hist=pd.concat([oldhist[~oldhist.model.isin(only)],hist],ignore_index=True)
    df.to_csv(RESULT/'synthetic_metrics.csv',index=False)
    hist.to_csv(RESULT/'training_history.csv',index=False)
    return df

def load_model(name,seed):
    ck=torch.load(CKPT/f'{name}_{seed}.pt',map_location='cpu',weights_only=True)
    m=PointwisePINN() if name=='PointwisePINN' else PolyCrystFormer(physics_bias=ck['config']['physics_bias'],prior=ck['config']['prior'])
    m.load_state_dict(ck['state']); m.eval()
    return m

def experimental():
    """First observed length is the initial condition. Fit only t<=12 h
    (excluding anchors from loss), freeze backbone; hold out 18 and 24 h.
    Effective rates and cap are nuisance parameters, not material constants.
    """
    torch.set_num_threads(2)
    raw=pd.read_csv(ROOT/'data/p3ht_growth.csv')
    temps=[54,66]
    times=np.arange(4,25); rel=(times-3)/24
    anchor=np.array([raw.query('temperature_C==@T and time_h==3').crystal_length_um.iloc[0] for T in temps])/50
    def inputs(p):
        # p: shared cap (normalized length) and two effective nominal rates.
        xx=np.zeros((2,len(times),8),np.float32)
        for i,T in enumerate(temps):
            xx[i]=np.column_stack([rel,np.full(len(times),(T-60)/20),
                           np.full(len(times),p[1+i]),np.zeros(len(times)),
                           np.ones(len(times)),np.full(len(times),p[0]),
                           np.full(len(times),.18),np.full(len(times),anchor[i])])
        return torch.tensor(xx)
    obs=np.array([raw.query('temperature_C==@T').crystal_length_um.values for T in temps])/50
    idx=np.array([6,9,12])-4; test_idx=np.array([18,24])-4
    model_list=[('Nominal kinetics',-1,None)]+[('PolyCrystFormer',s,load_model('PolyCrystFormer',s)) for s in SEEDS]
    preds=[]; fits=[]
    # anchored linear baseline (no bounds); two rates.
    tfit=(np.array([6,9,12])-3)/24
    slopes=((obs[:,1:4]-anchor[:,None])*tfit).sum(1)/(tfit*tfit).sum()
    linear=anchor[:,None]+slopes[:,None]*rel
    def collect(name,seed,pred):
        for i,T in enumerate(temps):
            for j,t in enumerate(times):
                m=raw[(raw.temperature_C==T)&(raw.time_h==t)]
                preds.append(dict(model=name,seed=seed,temperature_C=T,time_h=t,
                    prediction_um=50*float(pred[i,j]),observed_um=float(m.crystal_length_um.iloc[0]) if len(m) else np.nan,
                    partition=('holdout' if t in [18,24] else 'fit' if t in [6,9,12] else 'unobserved')))
    collect('Anchored linear',-1,linear)
    for name,seed,model in model_list:
        def predict(p):
            x=inputs(p)
            with torch.no_grad(): pr=prior_prediction(x) if model is None else model(x)[0]
            return pr.numpy()
        def err(p): return (predict(p)[:,idx]-obs[:,1:4]).ravel().astype(float)
        # finite-difference step avoids float32 rounding; capacity constrained only by training points.
        best=least_squares(err,[1.1,1.6,1.0],bounds=([.59,.1,.1],[2.5,8,8]),diff_step=.001,max_nfev=300)
        pred=predict(best.x); collect(name,seed,pred)
        fits.append(dict(model=name,seed=seed,capacity_um=best.x[0]*50,
                         effective_rate_54=best.x[1],effective_rate_66=best.x[2],
                         optimizer_success=bool(best.success),train_RMSE_um=50*np.sqrt(np.mean(best.fun**2))))
    df=pd.DataFrame(preds)
    # ensemble mean; preserve member predictions separately.
    df.to_csv(RESULT/'experimental_predictions_members.csv',index=False)
    agg=df.groupby(['model','temperature_C','time_h','partition'],as_index=False).agg(
        prediction_um=('prediction_um','mean'),member_min_um=('prediction_um','min'),
        member_max_um=('prediction_um','max'),observed_um=('observed_um','first'))
    agg.to_csv(RESULT/'experimental_predictions.csv',index=False)
    pd.DataFrame(fits).to_csv(RESULT/'experimental_calibration.csv',index=False)
    rows=[]
    for model,g in agg[agg.partition=='holdout'].groupby('model'):
        rows.append(dict(model=model,**metrics(g.observed_um/50,g.prediction_um/50),n_test=len(g)))
    m=pd.DataFrame(rows); m.to_csv(RESULT/'experimental_metrics.csv',index=False)
    print(m.to_string(index=False)); return m

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=45);p.add_argument('--experimental-only',action='store_true')
    args=p.parse_args()
    if not args.experimental_only: fit_synthetic(args.epochs)
    experimental()
