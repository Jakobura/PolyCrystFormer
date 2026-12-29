from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from train import load_model
from polycryst import make_synthetic,prior_prediction
P=Path(__file__).resolve().parent/'results'
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
def generate():
    df=pd.read_csv(P/'synthetic_metrics.csv')
    stats=df.groupby(['model','split']).RMSE_um.agg(['mean','std']).reset_index()
    names=['Nominal kinetics','PointwisePINN','Transformer','PriorTransformer','Poly_no_bias','Poly_no_residual','PolyCrystFormer']
    fig,ax=plt.subplots(figsize=(10,4.8)); q=np.arange(len(names))
    for j,split in enumerate(['ID','OOD']):
        v=stats[stats.split==split].set_index('model').reindex(names)
        ax.bar(q+(.19 if j else -.19),v['mean'],width=.36,yerr=v['std'].fillna(0),capsize=3,label=split,color=['#287c8e','#dc8d38'][j])
    ax.set_ylabel('RMSE (µm equivalent)');ax.set_xticks(q,names,rotation=20,ha='right');ax.legend(frameon=False)
    ax.set_title('Synthetic held-out trajectory error (mean ± SD across training seeds)')
    fig.tight_layout();fig.savefig(P/'synthetic_benchmark.png',dpi=220);plt.close(fig)
    exp=pd.read_csv(P/'experimental_predictions.csv'); raw=pd.read_csv(P.parent/'data/p3ht_growth.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),sharey=True)
    for ax,T in zip(axes,[54,66]):
        for model,g in exp[exp.temperature_C==T].groupby('model'):
            ax.plot(g.time_h,g.prediction_um,label=model,lw=2,ls={'Anchored linear':'--','Nominal kinetics':':','PolyCrystFormer':'-'}[model])
            if model=='PolyCrystFormer': ax.fill_between(g.time_h,g.member_min_um,g.member_max_um,alpha=.17,color='#2ca02c',label='Seed range')
        d=raw[raw.temperature_C==T]
        fit=d[d.time_h<=12]; test=d[d.time_h>12]
        ax.scatter(fit.time_h,fit.crystal_length_um,c='black',marker='o',s=37,label='Anchor / fit',zorder=5)
        ax.scatter(test.time_h,test.crystal_length_um,c='#c23d35',marker='D',s=48,label='Held out',zorder=5)
        ax.axvline(12,color='gray',ls='--',lw=1); ax.set_title(f'{T} °C');ax.set_xlabel('Time (h)');ax.grid(alpha=.15)
    axes[0].set_ylabel('Crystal length (µm)');axes[1].legend(fontsize=8,frameon=False)
    fig.suptitle('P3HT forecasting: model calibration ends at 12 h');fig.tight_layout();fig.savefig(P/'p3ht_forecast.png',dpi=220);plt.close(fig)
    torch.set_num_threads(2)
    x,y,_=make_synthetic(64,404,'ood')
    model=load_model('PolyCrystFormer',42)
    with torch.no_grad(): pred,h,a=model(x[:1],True); prior=prior_prediction(x[:1])
    fig,axes=plt.subplots(1,3,figsize=(12,3.6))
    hours=x[0,:,0].numpy()*24
    axes[0].plot(hours,x[0,:,1].numpy()*20+60,color='#c65c35');axes[0].set(xlabel='Time (h)',ylabel='Temperature (°C)',title='Held-out thermal history')
    axes[1].plot(hours,y[0]*50,label='Simulation truth',color='black');axes[1].plot(hours,pred[0]*50,label='PolyCrystFormer');axes[1].plot(hours,prior[0]*50,ls='--',label='Nominal prior');axes[1].set(xlabel='Time (h)',ylabel='Length (µm equivalent)',title='OOD trajectory');axes[1].legend(fontsize=8,frameon=False)
    im=axes[2].imshow(a[0].mean(0),origin='lower',cmap='viridis');axes[2].set(xlabel='Key token',ylabel='Query token',title='Learned causal attention');fig.colorbar(im,ax=axes[2],fraction=.046)
    fig.tight_layout();fig.savefig(P/'thermal_attention.png',dpi=220);plt.close(fig)
if __name__=='__main__':generate()
