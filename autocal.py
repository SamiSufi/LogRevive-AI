"""Conservative OCR-assisted suggestions for regular, single-track scans."""
import numpy as np
from scipy.ndimage import median_filter
from PIL import ImageOps
import subprocess,io,csv,re

def words(image,box,psm=6):
    x,y,_,_=box
    crop=ImageOps.autocontrast(image.crop(box).convert('L'))
    crop=crop.resize((crop.width*3,crop.height*3))
    buf=io.BytesIO(); crop.save(buf,format='PNG')
    p=subprocess.run(['tesseract','stdin','stdout','--psm',str(psm),'tsv'],input=buf.getvalue(),capture_output=True,timeout=15,check=True)
    out=[]
    for r in csv.DictReader(io.StringIO(p.stdout.decode(errors='replace')),delimiter='\t'):
        try:
            if float(r['conf'])<45 or not r['text'].strip(): continue
            out.append((r['text'].strip(),x+(float(r['left'])+float(r['width'])/2)/3,y+(float(r['top'])+float(r['height'])/2)/3))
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

def suggest(image):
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
