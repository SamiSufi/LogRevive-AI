"""Conservative OCR-assisted suggestions for regular, single-track scans."""
import numpy as np
from scipy.ndimage import median_filter
from PIL import ImageOps
import subprocess,io,csv,re

def words(image,box,psm=6,numeric=False):
    x,y,_,_=box
    crop=ImageOps.autocontrast(image.crop(box).convert('L'))
    crop=crop.resize((crop.width*3,crop.height*3))
    pad=15 if numeric else 0
    if pad: crop=ImageOps.expand(crop,border=pad,fill=255)
    buf=io.BytesIO(); crop.save(buf,format='PNG')
    args=['tesseract','stdin','stdout','--psm',str(psm)]
    if numeric: args+=['-c','tessedit_char_whitelist=0123456789.-']
    p=subprocess.run(args+['tsv'],input=buf.getvalue(),capture_output=True,timeout=15,check=True)
    out=[]
    for r in csv.DictReader(io.StringIO(p.stdout.decode(errors='replace')),delimiter='\t'):
        try:
            if float(r['conf'])<45 or not r['text'].strip(): continue
            out.append((r['text'].strip(),x+(float(r['left'])+float(r['width'])/2-pad)/3,y+(float(r['top'])+float(r['height'])/2-pad)/3))
        except (ValueError,KeyError,TypeError): pass
    return out

def grid(image):
    a=np.asarray(image.convert('L'),dtype=float); h,w=a.shape
    limits=[]
    for axis in (0,1):
        p=np.median(a,axis=axis); d=median_filter(p,size=9)-p
        idx=np.flatnonzero(d>max(12,float(d.max())*.25))
        runs=np.split(idx,np.flatnonzero(np.diff(idx)>1)+1)
        peaks=np.array([r[np.argmax(d[r])] for r in runs if len(r)])
        if len(peaks)<4 or peaks[-1]-peaks[0]<len(p)*.35: return None
        gaps=np.diff(peaks); step=np.median(gaps)
        if step<3 or np.mean(np.abs(gaps/step-np.maximum(1,np.round(gaps/step)))<.15)<.85: return None
        limits.append((int(peaks[0]),int(peaks[-1])))
    return (limits[0][0],limits[1][0],limits[0][1],limits[1][1])

def number_fit(tokens,axis,start,end):
    pairs=[]
    for text,x,y in tokens:
        if re.fullmatch(r'-?\d+(?:\.\d+)?',text):
            pos=(x,y)[axis]
            if start-8<=pos<=end+8: pairs.append((pos,float(text)))
    if len(pairs)<3: return None
    pairs=np.array(sorted(pairs)); p,v=pairs.T
    if np.ptp(p)<.65*(end-start): return None
    slope,inter=np.polyfit(p,v,1); predicted=slope*p+inter
    if np.ptp(v)<=0 or np.max(abs(v-predicted))>max(.01,.015*np.ptp(v)): return None
    dp=np.median(np.diff(p)); dv=np.median(np.diff(v))
    if dp<=0 or dv==0 or abs(slope*dp-dv)>abs(dv)*.08: return None
    values=[]
    for edge,pos,val in ((start,p[0],v[0]),(end,p[-1],v[-1])):
        k=(edge-pos)/dp; nearest=round(k)
        if abs(k-nearest)>.15 or abs(nearest)>1: return None
        values.append(float(round(val+nearest*dv,8)))
    return tuple(values)

def suggest_grid(image):
    result={}; roi=grid(image)
    if roi is None:return result
    result['roi']=roi; l,t,r,b=roi; w,h=image.size
    a=np.asarray(image.crop((l,t,r+1,b+1)).convert('RGB'),float)
    R,G,B=a.transpose(2,0,1)
    strength=[R-(G+B)/2,G-(R+B)/2,B-(R+G)/2]
    counts=np.array([(v>28).sum() for v in strength]); i=int(np.argmax(counts))
    if counts[i]>max(25,.0005*a.shape[0]*a.shape[1]) and counts[i]>2*max(1,np.partition(counts,-2)[-2]): result['color']=['Red','Green','Blue'][i]
    if l<5 or t<5: return result
    try:
        left=words(image,(0,max(0,t-15),l,b+min(14,h-b)),6)
        top=words(image,(max(0,l-22),max(0,t-45),min(w,r+23),t),6)
        header=words(image,(0,0,w,min(h,t+1)),6)
        ht=' '.join(z[0] for z in header).upper(); lt=' '.join(z[0] for z in left).upper()
        depth=number_fit(left,1,t,b); scale=number_fit(top,0,l,r)
        if depth and depth[1]>depth[0]:result['depth']=depth
        if scale and scale[0]!=scale[1]:result['scale']=scale
        if re.search(r'\bFT\b|\bFEET\b',lt+' '+ht):result['depth_unit']='FT'
        elif re.search(r'\bMETRES\b|\bMETERS\b|\bM\b',lt):result['depth_unit']='M'
        if re.search(r'GAMMA\s*RAY|\bGR\b',ht):result['mnemonic']='GR'
        if re.search(r'GAMMA\s*RAY\s*\(?\s*(?:GAPI|API)\b|\bGR\s*\(?\s*(?:GAPI|API)\b',ht) and result.get('mnemonic')=='GR':result['unit']='GAPI'
    except (OSError,subprocess.SubprocessError,ValueError): pass
    return result


def _runs(idx):
    return [v for v in np.split(idx,np.flatnonzero(np.diff(idx)>1)+1) if len(v)]

def framed_tracks(image):
    """Identify long vertical axis borders and matching horizontal end lines."""
    a=np.asarray(image.convert('L')); h,w=a.shape
    dark=a<155
    support=dark.mean(axis=0)
    peaks=[int(v[np.argmax(support[v])]) for v in _runs(np.flatnonzero(support>.64))]
    candidates=[]
    for l,r in zip(peaks,peaks[1:]):
        if r-l<max(35,w*.12):continue
        p=dark[:,l:r+1].mean(axis=1)
        rows=[int(v[np.argmax(p[v])]) for v in _runs(np.flatnonzero(p>.68))]
        if len(rows)<2:continue
        t,b=rows[0],rows[-1]
        if b-t<h*.48:continue
        if min(dark[t:b+1,l].mean(),dark[t:b+1,r].mean())<.65:continue
        candidates.append((l,t,r,b))
    return candidates

def _fit_axis(tokens,axis,start,end):
    """Fit printed linear labels, allowing isolated OCR errors and missing labels."""
    pairs=[]
    for word,x,y in tokens:
        if re.fullmatch(r'-?\d+(?:\.\d+)?',word):
            p=(x,y)[axis]
            if start-10<=p<=end+10:pairs.append((p,float(word)))
    if len(pairs)<3:return None
    pairs=np.array(sorted(pairs)); p,v=pairs.T
    candidates=[]
    for i in range(len(p)):
        for j in range(i+1,len(p)):
            if p[j]-p[i]<(end-start)*.45 or v[j]==v[i]:continue
            slope=(v[j]-v[i])/(p[j]-p[i])
            predicted=v[i]+slope*(p-p[i])
            tol=max(abs(slope)*4,abs(v[j]-v[i])*.018)
            good=np.abs(predicted-v)<=tol
            if good.sum()<3 or good.sum()<.75*len(p) or np.ptp(p[good])<.63*(end-start):continue
            pp,vv=p[good],v[good]
            if len(np.unique(vv))!=len(vv):continue
            m,c=np.polyfit(pp,vv,1)
            dv=np.diff(vv); dp=np.diff(pp)
            if not np.all(dv*m>0):continue
            step=float(dv[np.argmin(abs(dv))]); pitch=abs(step/m)
            if pitch<4 or np.max(abs(np.abs(dv/step)-np.round(np.abs(dv/step))))>.08:continue
            ends=[]
            for edge in (start,end):
                k=(m*edge+c-vv[0])/step
                if abs(k-round(k))>.18:break
                ends.append(float(round(vv[0]+round(k)*step,8)))
            if len(ends)==2 and ends[0]!=ends[1]:
                candidates.append((int(good.sum()),float(np.mean(abs(m*pp+c-vv))),tuple(ends)))
    if not candidates:return None
    candidates.sort(key=lambda q:(-q[0],q[1]))
    best=candidates[0]
    if any(q[0]==best[0] and q[2]!=best[2] and q[1]<best[1]+.1 for q in candidates):return None
    return best[2]

def _ink(image,roi):
    l,t,r,b=roi
    a=np.asarray(image.crop((l+4,t+4,r-3,b-3)).convert('RGB'),float)
    if not a.size:return None
    R,G,B=a.transpose(2,0,1)
    counts=np.array([(v>28).sum() for v in (R-(G+B)/2,G-(R+B)/2,B-(R+G)/2)])
    i=int(np.argmax(counts))
    if counts[i]>max(25,.0005*a.shape[0]*a.shape[1]) and counts[i]>2*max(1,np.partition(counts,-2)[-2]):
        return ['Red','Green','Blue'][i]
    # A dark monochrome curve, not merely a coloured curve on dark axes.
    dark=(a.max(axis=2)<140)&(np.ptp(a,axis=2)<30)
    if dark.mean()>.008 and counts.max()<max(25,dark.sum()*.15):
        return 'Black / dark'
    return None

def suggest_frame(image):
    frames=framed_tracks(image)
    if not frames:return {}
    w,h=image.size
    # Choose a recognisable GR track, not an unrelated adjacent graph.
    matches=[]
    for l,t,r,b in frames:
        if t<12:continue
        try:
            header=words(image,(max(0,l-8),0,min(w,r+9),max(1,t-11)),6)
            ht=' '.join(z[0] for z in header).upper()
            if re.search(r'\bGAMMA\b|\bGR\b',ht):
                matches.append(((l,t,r,b),ht))
        except (OSError,subprocess.SubprocessError,ValueError):continue
    if len(matches)!=1:return {}
    roi,ht=matches[0]; l,t,r,b=roi
    result={'roi':roi,'mnemonic':'GR'}
    if re.search(r'\b(?:GAPI|API)\b',ht):result['unit']='GAPI' if 'GAPI' in ht else 'API'
    color=_ink(image,roi)
    if color:result['color']=color
    try:
        # Value labels immediately above this track; depth labels may be at the far left.
        # Crop the numeric row separately from its title and frame; use padded numeric OCR.
        scales=[]
        for offset in (0,2,4):
            yend=t-offset
            if yend<=1:continue
            top=words(image,(max(0,l-14),max(0,t-20),min(w,r+15),yend),7,True)
            scale=_fit_axis(top,0,l,r)
            if scale:scales.append(scale)
        if scales and len(set(scales))==1:result['scale']=scales[0]
        left_edge=min(q[0] for q in frames if abs(q[1]-t)<=8 and abs(q[3]-b)<=8)
        if left_edge>5:
            left=words(image,(int(left_edge*.45),max(0,t-12),left_edge,min(h,b+13)),6,True)
            depth=_fit_axis(left,1,t,b)
            if depth and depth[0]<depth[1]:result['depth']=depth
            # Axis units are often printed vertically.
            label=image.crop((0,t,max(1,int(left_edge*.45)),b))
            for oriented in (label,label.rotate(90,expand=True),label.rotate(270,expand=True)):
                tokens=words(oriented,(0,0,oriented.width,oriented.height),6)
                label_text=' '.join(z[0] for z in tokens).upper()
                if re.search(r'\bMETERS\b|\bMETRES\b|\bM\b',label_text):result['depth_unit']='M';break
                if re.search(r'\bFEET\b|\bFT\b',label_text):result['depth_unit']='FT';break
            if 'depth_unit' not in result:
                lt=' '.join(z[0] for z in left).upper()
                if re.search(r'\bMETERS\b|\bMETRES\b|\bM\b',lt):result['depth_unit']='M'
                elif re.search(r'\bFEET\b|\bFT\b',lt):result['depth_unit']='FT'
    except (OSError,subprocess.SubprocessError,ValueError):pass
    return result

def suggest(image):
    # Retain existing regular-grid behaviour; framed plots are handled independently.
    framed=suggest_frame(image)
    if framed:return framed
    return suggest_grid(image)
