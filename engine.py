"""Trace one calibrated, unwrapped well-log curve from a raster track."""
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter1d


def demo(seed=41, damaged=True):
    rng=np.random.default_rng(seed); w,h=540,850; left,right,top,bottom=65,505,65,800
    yy=np.arange(top,bottom+1); z=np.linspace(1500,1650,len(yy)); t=np.linspace(0,1,len(yy))
    gr=np.clip(70+21*np.sin(18*t)+14*np.sin(55*t)+7*np.sin(130*t)+gaussian_filter1d(rng.normal(0,10,len(t)),3),8,142)
    xx=left+(right-left)*gr/150
    im=Image.new('RGB',(w,h),(247,244,233)); d=ImageDraw.Draw(im)
    d.text((left,16),'GAMMA RAY  |  GAPI',fill=(35,45,45)); d.text((left,40),'0',fill='black'); d.text((right-20,40),'150',fill='black')
    for x in np.linspace(left,right,11): d.line((x,top,x,bottom),fill=(185,183,170),width=1)
    for i,y in enumerate(np.linspace(top,bottom,31)):
        d.line((left,y,right,y),fill=(150,150,140) if i%5==0 else (201,198,187),width=1)
        if i%5==0: d.text((4,int(y)-5),str(int(1500+i*5)),fill=(65,65,65))
    d.line(list(zip(xx,yy)),fill=(25,95,55),width=3)
    if damaged:
        for a,b in [(240,252),(530,549)]: d.rectangle((left,a,right,b),fill=(247,244,233))
        arr=np.array(im,dtype=float); arr+=rng.normal(0,5,arr.shape[:2])[...,None]; im=Image.fromarray(np.clip(arr,0,255).astype('uint8')).filter(ImageFilter.GaussianBlur(.35))
    return im,pd.DataFrame({'Depth':z,'Value':gr}), (left,top,right,bottom)


def visible_extent(mask, monochrome=False):
    """Flag sustained blank edge intervals, not internal gaps.
    For monochrome framed logs, ignore border ticks and end-axis labels.
    This is a visible-ink extent estimate, not proof of acquisition history.
    """
    h,w=mask.shape
    outside=np.zeros(h,dtype=bool)
    if h<40 or w<25:return outside
    margin=max(2,int(np.ceil(w*.10))) if monochrome else 0
    cap=int(np.ceil(h*.04)) if monochrome else 0
    inner=mask[:,margin:w-margin] if margin else mask
    evidence=inner.any(axis=1)
    if cap:
        evidence[:cap]=False; evidence[-cap:]=False
    found=np.flatnonzero(evidence)
    if len(found)<max(12,int(h*.1)):return outside
    first,last=int(found[0]),int(found[-1])
    min_blank=max(12,int(np.ceil(h*.05)))
    def safe_blank(start,end):
        if end-start<max(5,int(np.ceil(h*.015))):return False
        # Side-only continuous strokes may be a real curve near an axis:
        # abstain instead of excluding those rows as blank.
        if monochrome:
            support=mask[start:end].any(axis=1).astype(int)
            if len(support)>=15 and np.convolve(support,np.ones(15),mode='valid').max()>=12:return False
        return True
    if first>=min_blank and safe_blank(cap,first):outside[:first]=True
    if h-1-last>=min_blank and safe_blank(last+1,h-cap):outside[last+1:]=True
    return outside


def trace(image, roi, depth_start, depth_end, vleft, vright, color='Green', sensitivity=65, max_jump=18, continuity=.09, scale='Linear', exclude_blank_ends=True):
    x0,y0,x1,y1=map(int,roi)
    if not (0<=x0<x1<image.width and 0<=y0<y1<image.height): raise ValueError('Track coordinates must be inside the image.')
    if depth_end<=depth_start or vleft==vright: raise ValueError('Depth must increase and scale endpoints must differ.')
    if scale=='Logarithmic' and min(vleft,vright)<=0: raise ValueError('Logarithmic scales require positive endpoints.')
    crop=image.crop((x0,y0,x1+1,y1+1)).convert('RGB'); origw,origh=crop.size
    # Limit working resolution, while retaining calibration in original pixels.
    crop.thumbnail((850,2400)); a=np.asarray(crop,dtype=np.float32)/255; h,w=a.shape[:2]
    r,g,b=a.transpose(2,0,1); gray=.299*r+.587*g+.114*b
    if color=='Green': strength=g-(r+b)/2
    elif color=='Red': strength=r-(g+b)/2
    elif color=='Blue': strength=b-(r+g)/2
    else: strength=1-gray
    threshold=(.32-.003*sensitivity) if color!='Black / dark' else (.75-.005*sensitivity)
    mask=strength>threshold
    # Suppress full-length gridlines for dark traces only; can also suppress flat curve segments.
    if color=='Black / dark':
        mask[:,mask.mean(axis=0)>.70]=False
        mask[mask.mean(axis=1)>.60,:]=False
    outside=visible_extent(mask,color=='Black / dark') if exclude_blank_ends else np.zeros(h,dtype=bool)
    mask[outside,:]=False
    emission=np.where(mask,1.0+np.clip(strength-threshold,0,1),-.75).astype(np.float32)
    prev=emission[0].copy(); back=np.zeros((h,w),np.int16); inds=np.arange(w); jump=max(1,min(int(max_jump),w-1))
    for y in range(1,h):
        best=prev.copy(); arg=inds.copy()
        for dx in range(1,jump+1):
            penalty=continuity*dx
            cand=prev[:-dx]-penalty; better=cand>best[dx:]
            best[dx:][better]=cand[better]; arg[dx:][better]=inds[:-dx][better]
            cand=prev[dx:]-penalty; better=cand>best[:-dx]
            best[:-dx][better]=cand[better]; arg[:-dx][better]=inds[dx:][better]
        prev=best+emission[y]; back[y]=arg
    path=np.empty(h,dtype=int); path[-1]=int(np.argmax(prev))
    for y in range(h-1,0,-1): path[y-1]=back[y,path[y]]
    # Use center of contiguous evidence run, avoiding a systematic edge bias.
    xs=path.astype(float); quality=np.zeros(h); observed=np.zeros(h,dtype=bool)
    for y,x in enumerate(path):
        if not mask[y,x]: continue
        l=u=x
        while l>0 and mask[y,l-1]: l-=1
        while u<w-1 and mask[y,u+1]: u+=1
        xs[y]=(l+u)/2; observed[y]=True
        count=int(np.count_nonzero(mask[y] & ~np.r_[False,mask[y,:-1]]))
        quality[y]=min(1.,.65+.35*max(0.,float(strength[y,x]-threshold)))/(1+.3*max(0,count-1)+.035*max(0,u-l-12))
    frac=xs/(w-1); values=vleft+(vright-vleft)*frac if scale=='Linear' else 10**(np.log10(vleft)+(np.log10(vright)-np.log10(vleft))*frac)
    values[~observed]=np.nan
    return pd.DataFrame({'Depth':np.linspace(depth_start,depth_end,h),'Value':values,'Evidence score':quality,'Status':np.where(outside,'Outside visible trace',np.where(observed,'Recovered','Missing')),'Pixel X':x0+frac*(origw-1),'Pixel Y':np.linspace(y0,y1,h)})


def apply_policy(df, threshold=.35, gap=0):
    out=df.copy(); low=(out['Status']=='Recovered')&(out['Evidence score']<threshold); out.loc[low,'Status']='Review'; out.loc[low,'Value']=np.nan
    if gap>0:
        val=out.Value.to_numpy(copy=True); n=len(val); i=0
        while i<n:
            if np.isfinite(val[i]): i+=1; continue
            j=i
            while j<n and not np.isfinite(val[j]): j+=1
            if i>0 and j<n and j-i<=gap and (out.Status.iloc[i:j]=='Missing').all():
                val[i:j]=np.linspace(val[i-1],val[j],j-i+2)[1:-1]; out.loc[out.index[i:j],'Status']='Interpolated'
            i=j
        out['Value']=val
    return out


def compare(df, ref):
    ref=ref[['Depth','Value']].dropna().sort_values('Depth').drop_duplicates('Depth'); z=ref.Depth.to_numpy(); v=ref.Value.to_numpy()
    if len(z)<2: raise ValueError('Reference requires at least two unique depths.')
    out=df.copy(); out['Reference']=np.interp(out.Depth,z,v,left=np.nan,right=np.nan)
    out['Error']=out.Value-out.Reference; valid=out[(out.Status=='Recovered') & out.Error.notna()]; e=valid.Error.to_numpy()
    if not len(e): return out,{'n':0,'mae':np.nan,'rmse':np.nan,'bias':np.nan,'r2':np.nan}
    ss=np.sum((valid.Reference-valid.Reference.mean())**2)
    return out,dict(n=len(e),mae=float(np.mean(abs(e))),rmse=float(np.sqrt(np.mean(e**2))),bias=float(np.mean(e)),r2=float(1-np.sum(e**2)/ss) if ss>0 else np.nan)


def overlay(image, roi, df):
    out=image.copy().convert('RGB'); d=ImageDraw.Draw(out); d.rectangle(roi,outline=(20,140,240),width=2)
    prev=None
    for row in df.itertuples(index=False,name=None):
        _,v,score,status,x,y=row[:6]
        if status not in ('Recovered','Review'): prev=None; continue
        col=(0,185,220) if status=='Recovered' else (255,130,20)
        if prev is not None: d.line((prev[0],prev[1],x,y),fill=col,width=2)
        else: d.ellipse((x-1,y-1,x+1,y+1),fill=col)
        prev=(x,y)
    return out


def las_text(df, mnemonic='GR', unit='GAPI', depth_unit='FT', well='UNKNOWN'):
    import re
    safe=lambda s: re.sub(r'[^A-Za-z0-9_ -]','',str(s)).strip() or 'UNKNOWN'
    mnemonic=safe(mnemonic).replace(' ','_'); unit=safe(unit).replace(' ','_'); depth_unit=safe(depth_unit); well=safe(well)
    z=df.Depth.to_numpy(); step=(z[-1]-z[0])/(len(z)-1)
    lines=['~Version Information',' VERS. 2.0 : CWLS LAS 2.0',' WRAP. NO : One line per depth','~Well Information',f' STRT.{depth_unit} {z[0]:.8f} : Start depth',f' STOP.{depth_unit} {z[-1]:.8f} : Stop depth',f' STEP.{depth_unit} {step:.8f} : Step',' NULL. -999.25 : Missing',f' WELL. {well} : Well name','~Curve Information',f' DEPT.{depth_unit} : Depth',f' {mnemonic}.{unit} : Raster recovered curve','~Other',' LogRevive prototype; see CSV for per-sample provenance.','~ASCII']
    lines.extend(f'{d:.8f} {v if np.isfinite(v) else -999.25:.8f}' for d,v in zip(z,df.Value)); return '\n'.join(lines)+'\n'
