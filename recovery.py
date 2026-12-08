"""Geometry suggestions and local Gaussian-process reconstruction.
Predictions are never substituted into observed measurements.
"""
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

def suggest_track(image):
    """Suggest the outer bounds of an axis-aligned grid, or abstain."""
    a=np.asarray(image.convert("RGB"),dtype=float)
    gray=a.mean(axis=2)
    ink=gray < min(205, np.percentile(gray,85)-22)
    h,w=ink.shape
    if h<40 or w<40: return None
    xs=np.flatnonzero(ink.mean(axis=0)>.42)
    if len(xs)<3 or xs[-1]-xs[0]<w*.2: return None
    l,r=int(xs[0]),int(xs[-1])
    ys=np.flatnonzero(ink[:,l:r+1].mean(axis=1)>.60)
    if len(ys)<3 or ys[-1]-ys[0]<h*.2: return None
    t,b=int(ys[0]),int(ys[-1])
    return (l,t,r,b)

def _runs(mask):
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return zip(edges[::2],edges[1::2])

def _kernel(x,y,ell):
    d=np.abs(x[:,None]-y[None,:])*np.sqrt(3)/ell
    return (1+d)*np.exp(-d)

def _fit_gap(values, start, end, context=48, log=False):
    """Fit a local Matern 3/2 GP using measured neighbors only."""
    n=len(values); left=np.flatnonzero(np.isfinite(values[:start]))[-context:]
    right=np.flatnonzero(np.isfinite(values[end:]))[:context]+end
    if len(left)<5 or len(right)<5 or left[-1]!=start-1 or right[0]!=end: return None
    idx=np.r_[left,right]; y=values[idx]
    if log:
        if np.any(y<=0): return None
        y=np.log10(y)
    center=float(np.mean(y)); amp=max(float(np.std(y)),1e-6)
    v=(y-center)/amp; x=idx.astype(float); target=np.arange(start,end,dtype=float)
    # Select correlation length and observation noise by marginal likelihood.
    best=None
    for ell in (2.,4.,8.,16.,32.,64.):
        base=_kernel(x,x,ell)
        for noise in (.015,.05,.15):
            K=base+np.eye(len(x))*(noise**2+1e-8)
            try:
                factor=cho_factor(K,lower=True,check_finite=False)
                alpha=cho_solve(factor,v,check_finite=False)
                loss=.5*v@alpha+np.log(np.diag(factor[0])).sum()
                if best is None or loss<best[0]: best=(loss,ell,factor,alpha)
            except np.linalg.LinAlgError: continue
    if best is None: return None
    _,ell,factor,alpha=best
    cross=_kernel(x,target,ell); mu=center+amp*(cross.T@alpha)
    var=np.maximum(0,1-np.sum(cross*cho_solve(factor,cross,check_finite=False),axis=0))
    sd=amp*np.sqrt(var); lo=mu-1.96*sd; hi=mu+1.96*sd
    linear=np.interp(target,[left[-1],right[0]],[y[len(left)-1],y[len(left)]])
    if log: mu,lo,hi,linear=(10**z for z in (mu,lo,hi,linear))
    return mu,lo,hi,linear

def reconstruct(df,max_gap=35,log=False):
    obs=df.Value.where(df.Status.eq("Recovered")).to_numpy(dtype=float)
    out=pd.DataFrame({"Depth":df.Depth,"Observed":obs,"Prediction":np.nan,"Model lower":np.nan,"Model upper":np.nan,"Linear baseline":np.nan,"Status":df.Status.copy()})
    for s,e in _runs(df.Status.eq("Missing").to_numpy()):
        if e-s>max_gap or s==0 or e==len(df): continue
        fit=_fit_gap(obs,s,e,log=log)
        if fit is None: continue
        out.iloc[s:e,2:6]=np.column_stack(fit)
        out.iloc[s:e,6]="Model estimate"
    return out

def blind_test(df,gap=20,log=False,max_trials=12):
    """Hide disjoint blocks of accepted samples, with no hidden truth used to fit."""
    obs=df.Value.where(df.Status.eq("Recovered")).to_numpy(dtype=float)
    candidates=[i for i in range(10,len(obs)-gap-10,gap+10) if np.isfinite(obs[i-5:i+gap+5]).all()]
    if len(candidates)>max_trials:
        candidates=[candidates[i] for i in np.linspace(0,len(candidates)-1,max_trials,dtype=int)]
    records=[]
    for s in candidates:
        e=s+gap; masked=obs.copy(); masked[s:e]=np.nan
        fit=_fit_gap(masked,s,e,log=log)
        if fit is None: continue
        mu,lo,hi,linear=fit
        records.append(pd.DataFrame({"Depth":df.Depth.iloc[s:e].to_numpy(),"Truth":obs[s:e],"Prediction":mu,"Linear":linear,"Lower":lo,"Upper":hi,"Block":s}))
    if not records: return pd.DataFrame()
    return pd.concat(records,ignore_index=True)
