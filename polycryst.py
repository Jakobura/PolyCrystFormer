"""PolyCrystFormer v0.1: causal, physics-biased kinetic Transformer.
All internal time is in units of 24 h, length in units of 50 µm,
temperature is standardized as (T_C-60)/20. Synthetic descriptors are
dimensionless phenomenological inputs, not measured P3HT constants.
"""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

L_SCALE = 50.
T_SCALE = 20.
TIME_SCALE = 24.

def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)

def nominal_hazard(x):
    # x = elapsed time, T, kmax, Topt, width, capacity, relaxation, L0
    return x[...,2]*torch.exp(-.5*((x[...,1]-x[...,3])/x[...,4])**2)

def make_synthetic(n, seed, mode="train", steps=24):
    """Independent synthetic trajectories, piecewise constant T per step.
    Reference solver: exact interval update of hidden mobility state and
    crystal length; quadrature of the relaxation over each interval.
    Simulation truth includes thermal memory absent from nominal prior.
    """
    rng=np.random.default_rng(seed)
    dt=1/steps
    end=np.arange(1,steps+1)*dt
    x=np.zeros((n,steps,8),np.float32)
    y=np.zeros((n,steps),np.float32)
    h=np.zeros_like(y)
    for i in range(n):
        if mode=="ood":
            k=rng.uniform(2.9,4.1); opt=rng.uniform(-.65,.65)
            width=rng.uniform(.48,.85); cap=rng.uniform(.9,1.6)
            relax=rng.uniform(.22,.48)
            # Distinct thermal programs: alternating ramp + oscillation.
            phase=rng.uniform(0,2*np.pi)
            temp=rng.uniform(-.3,.3)+.48*np.sin(4*np.pi*end+phase)+.45*(end-.5)
        else:
            k=rng.uniform(.7,2.9); opt=rng.uniform(-.45,.45)
            width=rng.uniform(.55,1.1); cap=rng.uniform(.65,1.55)
            relax=rng.uniform(.08,.28)
            if i%3==0: temp=np.full(steps,rng.uniform(-.8,.8))
            elif i%3==1: temp=np.linspace(rng.uniform(-.9,.2),rng.uniform(-.2,.9),steps)
            else: temp=np.repeat(rng.uniform(-.8,.8,3),math.ceil(steps/3))[:steps]
        l0=rng.uniform(.02,.16)
        x[i]=np.column_stack([end,temp,np.full(steps,k),np.full(steps,opt),
                    np.full(steps,width),np.full(steps,cap),
                    np.full(steps,relax),np.full(steps,l0)])
        l=l0; z=.35
        for j,T in enumerate(temp):
            q=np.exp(-.5*((T-opt)/width)**2)
            zeq=.2+.8*q
            decay=np.exp(-dt/relax)
            zavg=zeq+(z-zeq)*(relax/dt)*(1-decay)
            z=zeq+(z-zeq)*decay
            hz=k*q*(.35+.65*zavg)
            l=cap-(cap-l)*np.exp(-hz*dt)
            y[i,j]=l; h[i,j]=hz
    return torch.from_numpy(x),torch.from_numpy(y),torch.from_numpy(h)

class PhysicsAttention(nn.Module):
    def __init__(self,d=32,heads=4,bias=True):
        super().__init__()
        assert d%heads==0
        self.heads=heads; self.dk=d//heads; self.use_bias=bias
        self.qkv=nn.Linear(d,3*d); self.out=nn.Linear(d,d)
        self.alpha=nn.Parameter(torch.zeros(heads))
        self.beta=nn.Parameter(torch.zeros(heads))
    def forward(self,z,x):
        b,s,d=z.shape
        q,k,v=self.qkv(z).reshape(b,s,3,self.heads,self.dk).permute(2,0,3,1,4)
        logits=q@k.transpose(-1,-2)/math.sqrt(self.dk)
        if self.use_bias:
            dtemp=(x[:,None,:,1,None]-x[:,None,None,:,1]).abs()
            dtime=(x[:,None,:,0,None]-x[:,None,None,:,0]).abs()
            logits=logits-F.softplus(self.alpha)[None,:,None,None]*dtemp-F.softplus(self.beta)[None,:,None,None]*dtime
        mask=torch.ones(s,s,device=z.device,dtype=torch.bool).triu(1)
        a=logits.masked_fill(mask,float('-inf')).softmax(-1)
        out=(a@v).transpose(1,2).reshape(b,s,d)
        return self.out(out),a

class Block(nn.Module):
    def __init__(self,d,heads,bias):
        super().__init__()
        self.n1=nn.LayerNorm(d); self.n2=nn.LayerNorm(d)
        self.att=PhysicsAttention(d,heads,bias)
        self.ff=nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
    def forward(self,z,x):
        a,weights=self.att(self.n1(z),x)
        z=z+a; z=z+self.ff(self.n2(z))
        return z,weights

class PolyCrystFormer(nn.Module):
    """Predicts nonnegative effective hazard via causal attention;
    the exact piecewise-constant update enforces initial state,
    monotonic growth and a bounded length. No melting regime modeled.
    """
    def __init__(self,d=32,heads=4,layers=2,physics_bias=True,prior=True):
        super().__init__()
        self.prior=prior
        self.embed=nn.Linear(8,d)
        self.blocks=nn.ModuleList([Block(d,heads,physics_bias) for _ in range(layers)])
        self.head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,1))
    def forward(self,x,return_attention=False):
        z=self.embed(x)
        for block in self.blocks: z,att=block(z,x)
        raw=self.head(z).squeeze(-1)
        # Prior-centered correction bounded to avoid unstable extrapolation.
        if self.prior: hazard=nominal_hazard(x)*torch.exp(1.5*torch.tanh(raw))
        else: hazard=F.softplus(raw)
        dt=torch.diff(x[...,0],prepend=torch.zeros_like(x[:,:1,0]),dim=-1)
        cap=x[...,5]; l0=x[...,7]
        length=cap-(cap-l0)*torch.exp(-torch.cumsum(hazard*dt,dim=-1))
        if return_attention: return length,hazard,att
        return length,hazard

class PointwisePINN(nn.Module):
    """Pointwise MLP with the same prior-centered rate and integral decoder,
    but without attention or thermal-history context in its rate prediction."""
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(8,64),nn.Tanh(),nn.Linear(64,64),
                               nn.Tanh(),nn.Linear(64,1))
    def forward(self,x):
        hazard=nominal_hazard(x)*torch.exp(1.5*torch.tanh(self.net(x).squeeze(-1)))
        dt=torch.diff(x[...,0],prepend=torch.zeros_like(x[:,:1,0]),dim=-1)
        cap=x[...,5]; l0=x[...,7]
        return cap-(cap-l0)*torch.exp(-torch.cumsum(hazard*dt,dim=-1)),hazard

def predict_schedule(model, elapsed_hours, temperatures_C, *, initial_length_um,
                     capacity_um, kmax, optimum_C, width_C, relaxation_h):
    """Forecast a given piecewise-constant thermal schedule.
    elapsed_hours: strictly increasing positive interval-end times since anchor.
    temperatures_C: prescribed temperature during each interval.
    kmax is dimensionless per 24 h; width_C is a temperature difference.
    All descriptors must be provided; these are effective model inputs.
    """
    times=np.asarray(elapsed_hours,dtype=float)
    temp=np.asarray(temperatures_C,dtype=float)
    if times.ndim!=1 or len(times)==0 or temp.shape!=times.shape:
        raise ValueError("Time and temperature must be matching nonempty 1-D arrays.")
    if not np.isfinite(np.r_[times,temp,initial_length_um,capacity_um,kmax,optimum_C,width_C,relaxation_h]).all():
        raise ValueError("Inputs must be finite.")
    if times[0]<=0 or np.any(np.diff(times)<=0):
        raise ValueError("Elapsed times must be positive and strictly increasing.")
    if not (0<=initial_length_um<capacity_um and kmax>0 and width_C>0 and relaxation_h>0):
        raise ValueError("Require 0 <= initial length < capacity, and positive kinetic scales.")
    n=len(times)
    x=np.column_stack([times/24,(temp-60)/20,np.full(n,kmax),
          np.full(n,(optimum_C-60)/20),np.full(n,width_C/20),
          np.full(n,capacity_um/50),np.full(n,relaxation_h/24),
          np.full(n,initial_length_um/50)])
    model.eval()
    with torch.no_grad():
        length,hazard=model(torch.tensor(x[None],dtype=torch.float32))
    return length[0].numpy()*50,hazard[0].numpy()/24


def prior_prediction(x):
    dt=torch.diff(x[...,0],prepend=torch.zeros_like(x[:,:1,0]),dim=-1)
    cap=x[...,5]; l0=x[...,7]
    return cap-(cap-l0)*torch.exp(-torch.cumsum(nominal_hazard(x)*dt,-1))

def loss_fn(model,x,y,weight=.02):
    pred,h=model(x)
    data=(pred-y).square().mean()
    residual=(h-nominal_hazard(x)).square().mean()
    return data+weight*residual,data,residual

def metrics(y,p):
    y=np.asarray(y); p=np.asarray(p); e=p-y
    return dict(RMSE_um=float(np.sqrt(np.mean(e**2))*L_SCALE),
                MAE_um=float(np.mean(np.abs(e))*L_SCALE),
                relative_L2=float(np.linalg.norm(e)/max(np.linalg.norm(y),1e-12)))
