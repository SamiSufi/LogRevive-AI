import io, hashlib, json
from html import escape
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image, ImageOps, ImageDraw
from engine import demo, trace, apply_policy, compare, overlay, las_text
from recovery import reconstruct, blind_test
from autocal import suggest as suggest_calibration
from multiworkbench import render as render_multicurve
from copilot import local_intent, model_plan, HELP

st.set_page_config(page_title='LogRevive | Well log studio',page_icon='◫',layout='wide',initial_sidebar_state='collapsed')
st.markdown("""<style>
:root{--lr-bg:#e8eff5;--lr-panel:#f7faff;--lr-border:#b8c9d9;--lr-text:#203448;--lr-muted:#52677b;--lr-blue:#176a9f;--lr-steel:#314b63;--lr-rule:#cfdae5}
.block-container{max-width:none;padding:3.1rem .75rem 1rem}
header[data-testid="stHeader"]{background:#e8eff5;height:2.5rem}
[data-testid="stAppViewContainer"]{background:var(--lr-bg);color:var(--lr-text)}
[data-testid="stVerticalBlock"]{gap:.85rem}
[data-testid="stHorizontalBlock"]{gap:.55rem;align-items:flex-start}
[data-testid="stVerticalBlockBorderWrapper"]{background:#f7faff;border-radius:4px}
[data-testid="stMetric"]{border:1px solid var(--lr-border);border-radius:4px;background:white;padding:8px 10px}
[data-testid="stMetricValue"]{font-size:1.35rem;font-variant-numeric:tabular-nums}
.stMarkdown p{font-size:.83rem;line-height:1.5}
[data-testid="stCaptionContainer"] p,.stCaption{font-size:.78rem;line-height:1.5!important;color:#465c70!important;overflow-wrap:anywhere;white-space:normal}
.stMarkdown h3{font-size:1.08rem;margin:0;padding:.3rem 0;color:var(--lr-text)}
.stMarkdown h4{font-size:.94rem}
div[data-testid="stTabs"] [data-baseweb="tab-list"]{gap:0;background:linear-gradient(#f9fcff,#e0ebf5);border:1px solid #b8c9d9;border-bottom-color:#a7bacb;border-radius:3px;padding:3px 4px 0}
div[data-testid="stTabs"] button[data-baseweb="tab"]{font-weight:600;font-size:12px;min-height:34px;padding:6px 13px;color:#344c62;border:1px solid transparent;border-radius:4px 1px 0 0}
div[data-testid="stTabs"] button[aria-selected="true"]{background:#fff;border-color:#b8c9d9;border-bottom-color:#fff;color:#155d91}
div[data-testid="stTabs"] [data-baseweb="tab-highlight"]{background:#176a9f;height:2px}
[data-testid="stWidgetLabel"] p{font-size:12px!important;font-weight:600;color:var(--lr-text);line-height:1.35}
[data-testid="stWidgetLabel"]{margin-bottom:2px}
[data-testid="stButton"] button,[data-testid="stDownloadButton"] button{border-radius:2px;min-height:32px;font-size:12px;border-color:#b8c9d9;background:linear-gradient(#fff,#edf4fa);color:#29465e}
[data-testid="stButton"] button:hover,[data-testid="stDownloadButton"] button:hover{background:#dceefa;border-color:#176a9f}
[data-testid="stNumberInput"] input,[data-testid="stTextInput"] input{font-size:13px;font-variant-numeric:tabular-nums}
[data-baseweb="input"],[data-baseweb="select"]>div{border-radius:4px!important;border-color:#b8c9d9!important;background:#fff}
[data-testid="stNumberInput"] button{padding-left:6px;padding-right:6px;background:#eff5fa}
[data-testid="stExpander"] details{border-radius:4px;border:1px solid var(--lr-border);background:#f6faff}
[data-testid="stSlider"]{padding-bottom:3px}
[data-testid="stPlotlyChart"]{background:#fff;border:1px solid #9bb0c2;border-radius:3px;overflow:hidden}
.lr-top{display:flex;align-items:center;justify-content:space-between;background:linear-gradient(#234965,#18344d);color:#fff;padding:8px 12px;border:1px solid #18344d;border-radius:4px;min-height:42px}
.lr-brand{display:flex;gap:9px;align-items:center;font-size:16px;font-weight:650;letter-spacing:.015em}
.lr-icon{display:inline-grid;place-items:center;width:26px;height:26px;background:#eaf5fd;color:#176a9f;border:1px solid #9bbbd5;border-radius:4px;font-family:monospace;font-size:18px}
.lr-version{font-size:11px;color:#d5e6f3;letter-spacing:.04em}
.lr-panel{background:linear-gradient(#f4f9fd,#dce9f4);border:1px solid var(--lr-border);border-radius:3px;padding:6px 8px;color:#28465f;font-weight:650;font-size:12px;min-height:32px;display:flex;align-items:center;margin-bottom:5px;box-sizing:border-box}
.lr-tree{font-family:inherit;font-size:12px;line-height:1.85;background:#fff;border:1px solid var(--lr-border);border-radius:3px;padding:8px;color:var(--lr-text)}
.lr-tree .root{font-weight:700;color:#28465f}
.lr-tree .selected{background:#d7eafa;border-left:3px solid #176a9f;padding-left:5px}
.lr-tree .folder{color:#997323;font-weight:650}
.lr-tree .raster{color:#687580}.lr-tree .curve{color:#16733c}.lr-tree .qc{color:#a66c17}.lr-tree .model{color:#67479b}
.lr-status{display:flex;gap:14px;flex-wrap:wrap;align-items:center;background:#f0f6fb;border:1px solid var(--lr-border);border-radius:3px;padding:7px 9px;font-size:11px;font-family:inherit;font-variant-numeric:tabular-nums;color:#344c62}
.lr-ok{color:#17603a;font-weight:650}.lr-warn{color:#a42a29;font-weight:650}
.lr-trackhead{border:1px solid var(--lr-border);border-radius:3px;background:#f7faff;padding:7px 9px;font-size:11px;color:var(--lr-text);line-height:1.65}
.lr-section{font-size:11px;letter-spacing:.04em;text-transform:uppercase;font-weight:700;color:var(--lr-muted)}
.lr-note{font-size:12px;color:var(--lr-muted)}
@media(max-width:850px){.block-container{padding-left:.5rem;padding-right:.5rem}.lr-version{font-size:9px}.lr-brand{font-size:15px}}
.lr-summary{background:#fff;border:1px solid var(--lr-border);padding:10px;font-size:12px;line-height:1.5;overflow-wrap:anywhere}
.lr-summary dl{display:grid;grid-template-columns:auto minmax(0,1fr);gap:6px 8px;margin:4px 0 0}.lr-summary dt{color:#52677b}.lr-summary dd{margin:0;font-weight:550;text-align:right;font-variant-numeric:tabular-nums}
.lr-context{background:#f7faff;border-left:3px solid #176a9f;padding:7px 9px;line-height:1.5;font-size:12px;color:#344c62;overflow-wrap:anywhere}
.lr-state{font-size:12px;color:#17603a;padding:6px 4px;line-height:1.5;font-weight:600}
[data-testid="stCaptionContainer"]{min-height:1.2rem;padding:3px 0 5px;box-sizing:border-box}
.lr-chat{padding:9px 10px;border:1px solid #c7d8e6;line-height:1.5;font-size:12px;white-space:normal;overflow-wrap:anywhere;border-radius:7px;margin:2px 0;box-sizing:border-box}
.lr-chat.assistant{background:#fff;color:#243f56;margin-right:12px}
.lr-chat.user{background:#d6ebfc;color:#1b466b;border-color:#b5d3e9;margin-left:22px}
.lr-chatmode{font-size:11px;line-height:1.5;padding:9px 0;color:#28644c;font-weight:600;white-space:normal}

[data-testid="stAppViewContainer"]{background:var(--lr-bg)}
[data-testid="stButton"] button[kind="primary"],[data-testid="stFormSubmitButton"] button[kind="primary"]{background:#176a9f!important;color:#fff!important;border:1px solid #135b89!important}
[data-testid="stButton"] button[kind="primary"]:hover,[data-testid="stFormSubmitButton"] button[kind="primary"]:hover{background:#13557f!important;color:white!important}
[data-testid="stFileUploaderDropzone"]{background:#f8fbfe;border:1px dashed #a4bbce;border-radius:5px}
[data-testid="stForm"]{background:#f7faff;border-color:#c4d5e3}
[data-testid="stExpander"] details summary{color:#29465e;font-weight:550}
.lr-top{box-shadow:0 2px 5px rgba(24,52,77,.10);min-height:44px}
.lr-panel{background:#dfebf6;border-left:3px solid #377ba8;box-shadow:none}
.lr-summary,.lr-tree{box-shadow:0 1px 3px rgba(24,52,77,.04)}
.lr-status{background:#f7fbff}
.lr-chat.assistant{background:#f8fbfe}
.lr-chat.user{background:#d9ecfb}
</style>""",unsafe_allow_html=True)
def toggle_presentation():
 st.session_state['presentation_mode']=not st.session_state.get('presentation_mode',False)

present=st.session_state.get('presentation_mode',False)
if present:
 st.markdown("""<style>
 header[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stDecoration"],[data-testid="stAppDeployButton"],.stAppDeployButton{display:none!important}
 [data-testid="stMainBlockContainer"],.block-container{max-width:none!important;width:100%!important;padding:.55rem .65rem .75rem!important}
 [data-testid="stAppViewContainer"]{padding-top:0!important}
 .lr-top{min-height:38px;padding:5px 10px;box-shadow:none}
 [data-testid="stHorizontalBlock"]{gap:.55rem}
 div[data-testid="stTabs"] [data-baseweb="tab-list"]{padding-top:1px}
 div[data-testid="stTabs"] button[data-baseweb="tab"]{min-height:30px;padding:5px 10px}
 </style>""",unsafe_allow_html=True)
brand_bar,presentation_bar=st.columns([5.5,1.35],gap='small',vertical_alignment='center')
with brand_bar:
 st.markdown("""<div class="lr-top"><div class="lr-brand"><span class="lr-icon">∿</span> LogRevive <span style="font-weight:400;font-size:12px;color:#e2e5e8">| Well Log Workbench</span></div><div class="lr-version">Research &nbsp; | &nbsp; 0.8.3</div></div>""",unsafe_allow_html=True)
with presentation_bar:
 st.button('Exit presentation' if present else '⛶ Presentation mode',key='presentation_toggle',on_click=toggle_presentation,use_container_width=True,help='Expand the whole workbench. Press F11 for true browser fullscreen.')

project, workspace, properties = st.columns([1.23,4.65,1.72],gap='small')
with project:
 st.markdown('<div class="lr-panel">▾ Project explorer</div>',unsafe_allow_html=True)
 source=st.radio('Data source',['Upload a well log','Try sample log','Synthetic multi-curve demo'],key='workbench_source_v082')
 if source=='Try sample log':
  damaged=st.toggle('Damaged scan',True)
 elif source=='Upload a well log':
  upload=st.file_uploader('Import log',['png','jpg','jpeg','tif','tiff','pdf'],help='PDF, TIFF, PNG, JPG')
 st.markdown("""<div class="lr-tree"><div class="root"><span class="folder">▾</span> Current project</div><div>&nbsp; ▾ Well datasets</div><div>&nbsp;&nbsp;&nbsp; ▾ Active well</div><div class="selected">&nbsp;&nbsp;&nbsp;&nbsp; <span class="raster">▧</span> Raster source</div><div>&nbsp;&nbsp;&nbsp;&nbsp; <span class="curve">∿</span> Recovered curve</div><div>&nbsp;&nbsp;&nbsp;&nbsp; <span class="qc">▥</span> Evidence / QC</div><div>&nbsp;&nbsp;&nbsp;&nbsp; <span class="model">⋯</span> Model estimates</div><div>&nbsp; ▾ Output</div><div>&nbsp;&nbsp;&nbsp; LAS / CSV / Audit</div></div>""",unsafe_allow_html=True)
 with st.expander('Workflow guide'):
  st.write('1. Upload a scan. 2. Check the proposed calibration, then click Digitise & recover. 3. Inspect the result. 4. Validate with a matching reference and export.')
if source=='Synthetic multi-curve demo':
 with workspace:
  st.markdown('<div class="lr-panel">▾ Synthetic training workspace</div>',unsafe_allow_html=True)
  render_multicurve(None,'synthetic_demo',demo_mode=True,source_name='Synthetic multi-curve demo')
 with properties:
  st.markdown('<div class="lr-panel">▾ Demo dataset</div>',unsafe_allow_html=True)
  st.info('Training data only. Select Upload a well log to return to actual scan digitisation.')
 st.stop()
if source=='Try sample log':
 image,reference,default_roi=demo(damaged=damaged); name='Synthetic GR benchmark'; digest=hashlib.sha256(image.tobytes()).hexdigest()
 page=1; rotation=0
else:
 if upload is None:
  workspace.info('Import a scan in Project explorer, or select Try sample log to explore the workspace.')
  st.stop()
 name=upload.name; raw=upload.getvalue(); digest=hashlib.sha256(raw).hexdigest(); reference=None; page=1
 try:
  with project.expander('Page and image orientation'):
   u,v=st.columns(2)
   if name.lower().endswith('.pdf'):
    import fitz
    with fitz.open(stream=raw,filetype='pdf') as doc:
     page=u.number_input('PDF page',1,len(doc),1,key='pdf'+digest[:12]); p=doc[int(page)-1]; zoom=min(2.,2400/max(p.rect.width,p.rect.height)); pix=p.get_pixmap(matrix=fitz.Matrix(zoom,zoom),alpha=False); image=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
   else:
    with Image.open(io.BytesIO(raw)) as im:
     if getattr(im,'n_frames',1)>1:
      page=u.number_input('TIFF page',1,im.n_frames,1,key='tiff'+digest[:12]); im.seek(int(page)-1)
     image=ImageOps.exif_transpose(im).convert('RGB'); image.thumbnail((2200,3200))
   rotation=v.selectbox('Rotate scan',[0,90,180,270]); image=image.rotate(rotation,expand=True)
  default_roi=(int(image.width*.1),int(image.height*.1),int(image.width*.9),int(image.height*.9))
 except Exception as e:
  st.error(f'Unable to read source: {e}'); st.stop()
if min(image.size)<3:
 st.error('Scan is too small.'); st.stop()

with workspace:
 studio, calibration, lab, quality, delivery, multi=st.tabs(['LogView','Raster','Recovery','QC / Validate','Export','Multi-curve'])
is_demo=source=='Try sample log'
key='v08'+digest[:12]+str(image.size)+str(page)+str(rotation)
@st.cache_data(show_spinner=False)
def cached_suggestions(png,version='framed-v2'):
 return suggest_calibration(Image.open(io.BytesIO(png)))

buf=io.BytesIO(); image.save(buf,format='PNG')
if is_demo:
 hints={'roi':default_roi,'depth':(1500.,1650.),'scale':(0.,150.),'depth_unit':'FT','mnemonic':'GR','unit':'GAPI','color':'Green'}
else:
 with st.spinner('Reading grid, depth labels and curve header…'):
  hints=cached_suggestions(buf.getvalue())
fields=['roi','depth','scale','depth_unit','mnemonic','unit','color']
complete=all(f in hints for f in fields)
suggested_roi=hints.get('roi',default_roi)
depth_hint=hints.get('depth',(None,None)); scale_hint=hints.get('scale',(None,None))
depth_options=['FT','M']; color_options=['Green','Black / dark','Red','Blue']
with properties:
 st.markdown('<div class="lr-panel">▾ Quick setup</div>',unsafe_allow_html=True)
 if not complete:
  missing_labels={'roi':'track edges','depth':'depth range','scale':'value scale','depth_unit':'depth unit','mnemonic':'curve type','unit':'curve unit','color':'ink colour'}
  st.info('Needs review: '+', '.join(missing_labels[f] for f in fields if f not in hints)+'.')
 with st.expander('Track selection & measurement scale',expanded=not complete):
  if 'roi' not in hints: st.caption('Select track boundaries in Raster.')
  xs=st.slider('Track X edges (pixels)',0,image.width-1,(suggested_roi[0],suggested_roi[2]),key='x'+key)
  ys=st.slider('Depth Y edges (pixels)',0,image.height-1,(suggested_roi[1],suggested_roi[3]),key='y'+key)
  roi=(xs[0],ys[0],xs[1],ys[1])
  a1,a2=st.columns(2)
  z0=a1.number_input('Top depth',value=depth_hint[0],key='z0'+key)
  z1=a2.number_input('Bottom depth',value=depth_hint[1],key='z1'+key)
  unit_depth=st.selectbox('Depth unit',depth_options,index=depth_options.index(hints['depth_unit']) if hints.get('depth_unit') in depth_options else None,key='du'+key)
  b1,b2=st.columns(2)
  a=b1.number_input('Left scale',value=scale_hint[0],key='a'+key)
  b=b2.number_input('Right scale',value=scale_hint[1],key='b'+key)
  scale=st.selectbox('Track scale',['Linear','Logarithmic'],index=0 if 'scale' in hints else None,key='scale'+key)
  c1,c2=st.columns(2)
  mnemonic=c1.text_input('Curve mnemonic',hints.get('mnemonic',''),key='mn'+key)
  unit=c2.text_input('Curve unit',hints.get('unit',''),key='unit'+key)
  color=st.selectbox('Curve ink',color_options,index=color_options.index(hints['color']) if hints.get('color') in color_options else None,key='ink'+key)
  well=st.text_input('Well name',name,key='well'+key)
 with st.expander('Advanced extraction settings'):
  sensitivity=st.slider('Ink sensitivity',0,100,65)
  jump=st.slider('Maximum curve movement (working pixels / row)',1,50,18)
  continuity=st.slider('Continuity penalty',0.0,.4,.09,.01)
  threshold=st.slider('Minimum evidence score',0.,1.,.35,.05)
  gap=st.slider('Fill short missing gaps (samples; optional)',0,50,0)
  exclude_blank=st.checkbox('Detect blank curve ends',value=True,help='Separate sustained blank edges from interior gaps. Turn off if the ends are known to contain missing measurements.')
  st.caption('Evidence score is a heuristic, not a probability. Filled gaps are labelled as interpolated.')
 ready=all(v is not None for v in (z0,z1,a,b,unit_depth,color,scale)) and bool(mnemonic.strip() and unit.strip())
 if ready:
  ready=z1>z0 and a!=b and roi[0]<roi[2] and roi[1]<roi[3] and (scale!='Logarithmic' or min(a,b)>0)
 if ready:
  st.markdown(f'<div class="lr-summary"><b>{escape(mnemonic)} · {escape(unit)}</b><dl><dt>Depth</dt><dd>{z0:g}–{z1:g} {escape(unit_depth)}</dd><dt>Scale</dt><dd>{a:g}–{b:g} · {escape(scale)}</dd><dt>Ink</dt><dd>{escape(color)}</dd></dl></div>',unsafe_allow_html=True)
 else:
  st.warning('Complete the calibration fields and check the limits.')
 signature=hashlib.sha256(repr((key,roi,z0,z1,a,b,unit_depth,unit,scale,mnemonic,color)).encode()).hexdigest()[:20]
 demo_original=is_demo and ready and roi==default_roi and z0==1500. and z1==1650. and a==0. and b==150. and scale=='Linear' and unit_depth=='FT' and unit.upper()=='GAPI' and mnemonic.upper()=='GR' and color=='Green'
 auto_ready=bool(ready and complete and roi==tuple(hints['roi']) and (z0,z1)==tuple(hints['depth']) and (a,b)==tuple(hints['scale']) and unit_depth==hints['depth_unit'] and mnemonic==hints['mnemonic'] and unit==hints['unit'] and color==hints['color'] and scale=='Linear')
 if st.button('Confirm calibration' if auto_ready else 'Digitise & recover',type='primary',use_container_width=True,disabled=not ready,key='run'+key):
  st.session_state['approved_calibration']=signature
 confirmed=bool(ready and (demo_original or st.session_state.get('approved_calibration')==signature))
 calibrated=bool(confirmed or auto_ready)
 if confirmed:
  st.markdown('<div class="lr-state">● Calibration confirmed</div>',unsafe_allow_html=True)
 elif auto_ready:
  st.markdown('<div class="lr-state">● Automatically calibrated</div>',unsafe_allow_html=True)
  st.caption('Preview from detected labels. Verify against the scan before using measurements.')
 elif ready:
  st.caption('Review calibration and run.')
with calibration:
 st.markdown('<div class="lr-panel">▾ Source scan</div>',unsafe_allow_html=True)
 preview=image.copy(); ImageDraw.Draw(preview).rectangle(roi,outline=(20,140,240),width=3)
 st.image(preview,caption='Blue outline: selected track',width=650)

with multi:
 base=dict(mnemonic=mnemonic,unit=unit,roi=roi,a=a,b=b,scale=scale,color=color,z0=z0,z1=z1,depth_unit=unit_depth) if calibrated else None
 render_multicurve(image,key+(signature if calibrated else 'unconfirmed'),base,source_name=name,base_confirmed=confirmed)

if not calibrated:
 with studio:
  st.info('Review only the unreadable fields in Quick setup, then click Digitise & recover.')
  st.image(preview,caption='Source scan with suggested track outline',width=510)
 st.stop()


@st.cache_data(show_spinner=False)
def cached_trace(png,roi,z0,z1,a,b,color,sensitivity,jump,continuity,scale,exclude_blank):
 return trace(Image.open(io.BytesIO(png)),roi,z0,z1,a,b,color,sensitivity,jump,continuity,scale,exclude_blank_ends=exclude_blank)
try:
 with st.spinner('Tracing ink evidence through depth…'):
  raw_df=cached_trace(buf.getvalue(),roi,z0,z1,a,b,color,sensitivity,jump,continuity,scale,exclude_blank); df=apply_policy(raw_df,threshold,gap)
except ValueError as e: st.error(str(e)); st.stop()

@st.cache_data(show_spinner=False)
def cached_estimates(data,max_gap,log):
 return reconstruct(data,max_gap,log)
lab_input=apply_policy(raw_df,threshold,0)
copilot_id=signature
pending=st.session_state.pop('copilot_pending',None)
action=payload=None
if pending and pending[0]==copilot_id:
 action,payload=pending[1:]
 if action=='limit': st.session_state['recovery_gap']=payload
 if action=='show': st.session_state['show_predictions']=payload
main_gap=int(st.session_state.get('recovery_gap',35))
estimates=cached_estimates(lab_input,main_gap,scale=='Logarithmic')
n=len(df); counts=df.Status.value_counts()
outside=df.Status.eq('Outside visible trace')
active_n=int((~outside).sum()); outside_n=int(outside.sum())
active_depth=df.loc[~outside,'Depth']
visible_range=f'{active_depth.iloc[0]:.1f}–{active_depth.iloc[-1]:.1f} {unit_depth}' if active_n else 'Not detected'
coverage=counts.get('Recovered',0)/max(1,active_n)
auto_image=overlay(image,roi,df)
box=(roi[0],roi[1],roi[2]+1,roi[3]+1)
original_track=image.crop(box); overlay_track=auto_image.crop(box)
with studio:
 st.markdown('<div class="lr-panel">▾ Well section</div>',unsafe_allow_html=True)
 st.markdown(f'<div class="lr-context">{escape(mnemonic)} ({escape(unit)}) &nbsp; | &nbsp; {z0:g}–{z1:g} {escape(unit_depth)} &nbsp; | &nbsp; {"Synthetic sample" if is_demo else "Uploaded scan"}</div>',unsafe_allow_html=True)
 mask=lab_input.Status.isin(['Missing','Review']).to_numpy()
 breaks=np.flatnonzero(np.diff(np.r_[False,mask,False]))
 intervals=[]
 for start,end in zip(breaks[::2],breaks[1::2]):
  segment=estimates.iloc[start:end]
  lo=float(df.Depth.iloc[start]); hi=float(df.Depth.iloc[end-1])
  intervals.append(dict(top=lo,bottom=hi,samples=int(end-start),estimated=int(segment.Prediction.notna().sum()),status='Modelled' if segment.Prediction.notna().all() else 'Partly modelled' if segment.Prediction.notna().any() else 'Unresolved'))
 t1,t2=st.columns([1,2])
 mode=t1.radio('Cursor',['Zoom','Pan'],horizontal=True,key='cursor')
 choices=['Full log','Custom depth']+[f'Gap {i+1}: {v["top"]:.2f}–{v["bottom"]:.2f} {unit_depth}' for i,v in enumerate(intervals)]
 nav_key='nav'+hashlib.sha256(repr((key,roi,z0,z1,threshold,gap,main_gap)).encode()).hexdigest()[:12]
 range_key='range'+hashlib.sha256(repr((key,z0,z1)).encode()).hexdigest()[:12]
 if action=='gap' and 1<=payload<=len(intervals): st.session_state[nav_key]=choices[payload+1]
 elif action=='full': st.session_state[nav_key]='Full log'
 elif action=='depth':
  st.session_state[nav_key]='Custom depth'; st.session_state[range_key]=tuple(payload)
 nav=t2.selectbox('Jump to depth interval',choices,key=nav_key)
 if nav=='Custom depth':
  depth_window=st.slider('Depth range',float(z0),float(z1),(float(z0),float(z1)),key='range'+hashlib.sha256(repr((key,z0,z1)).encode()).hexdigest()[:12])
  if depth_window[0]>=depth_window[1]: depth_window=(z0,z1)
 elif nav=='Full log':
  depth_window=(z0,z1)
 else:
  v=intervals[choices.index(nav)-2]; padding=max((v['bottom']-v['top'])*2,(z1-z0)*.035)
  depth_window=(max(z0,v['top']-padding),min(z1,v['bottom']+padding))
 show_predictions=st.checkbox('Show model estimates',value=True,key='show_predictions')
 st.markdown(f'<div class="lr-status"><span class="lr-ok">● {coverage:.1%} coverage</span><span class="lr-warn">Missing {counts.get("Missing",0):,}</span><span>Review {counts.get("Review",0):,}</span><span>Interpolated {counts.get("Interpolated",0):,}</span><span>In trace {active_n:,}</span><span>Outside {outside_n:,}</span></div>',unsafe_allow_html=True)
 curve_color={"GR":"#16733c","SP":"#2455a4","RHOB":"#a52b35","NPHI":"#2455a4","RT":"#a52b35","RES":"#a52b35","DT":"#70419c"}.get(mnemonic.strip().upper(),"#176c43")
 fig=make_subplots(rows=1,cols=4,shared_yaxes=True,horizontal_spacing=.022,column_widths=[.29,.29,.34,.08],subplot_titles=['Original raster','Trace overlay',mnemonic+' · '+unit,'QC'])
 for col,pic in [(1,original_track),(2,overlay_track)]:
  fig.add_trace(go.Scatter(x=[0,1],y=[z0,z1],mode='markers',marker=dict(opacity=0),hoverinfo='skip',showlegend=False),row=1,col=col)
  suffix='' if col==1 else str(col)
  fig.add_layout_image(dict(source=pic,xref='x'+suffix,yref='y'+suffix,x=0,y=z0,sizex=1,sizey=z1-z0,xanchor='left',yanchor='top',sizing='stretch',layer='below'))
  fig.update_xaxes(range=[0,1],showticklabels=False,showgrid=False,zeroline=False,fixedrange=True,row=1,col=col)
  fig.update_yaxes(showgrid=False,zeroline=False,row=1,col=col)
 fig.add_trace(go.Scatter(x=df.Value.where(df.Status=='Recovered'),y=df.Depth,mode='lines+markers',marker=dict(size=1.5,color=curve_color),line=dict(color=curve_color,width=1.45),name='Recovered',connectgaps=False,hovertemplate='Depth %{y:.2f} '+unit_depth+'<br>Value %{x:.3f} '+unit+'<extra>Recovered</extra>'),row=1,col=3)
 fig.add_trace(go.Scatter(x=df.Value.where(df.Status=='Interpolated'),y=df.Depth,mode='markers',marker=dict(color='#7850a8',size=5),name='Interpolated'),row=1,col=3)
 if show_predictions:
  fig.add_trace(go.Scatter(x=estimates.Prediction,y=estimates.Depth,mode='lines+markers',line=dict(color='#b043a1',width=2,dash='dot'),marker=dict(size=3),name='Model estimate',connectgaps=False,hovertemplate='Depth %{y:.2f}<br>Estimate %{x:.3f}<extra>Not measured</extra>'),row=1,col=3)
 missing=df.Status.isin(['Missing','Review']).to_numpy()
 edges=np.flatnonzero(np.diff(np.r_[False,missing,False]))
 for start,end in list(zip(edges[::2],edges[1::2]))[:250]:
  step=(z1-z0)/max(1,n-1); lo=max(z0,float(df.Depth.iloc[start])-step/2); hi=min(z1,float(df.Depth.iloc[end-1])+step/2)
  fig.add_hrect(y0=lo,y1=hi,fillcolor='#c73833',opacity=.10,line_width=0,layer='below',row=1,col=3)
 blank_edges=np.flatnonzero(np.diff(np.r_[False,outside.to_numpy(),False]))
 for start,end in zip(blank_edges[::2],blank_edges[1::2]):
  step=(z1-z0)/max(1,n-1); lo=max(z0,float(df.Depth.iloc[start])-step/2); hi=min(z1,float(df.Depth.iloc[end-1])+step/2)
  fig.add_hrect(y0=lo,y1=hi,fillcolor='#a3aeb8',opacity=.17,line_width=0,layer='below',row=1,col=3)
 qc=df.Status.map({'Outside visible trace':0,'Missing':1,'Review':2,'Interpolated':3,'Recovered':4}).fillna(1).to_numpy()
 fig.add_trace(go.Heatmap(x=[0],y=df.Depth,z=qc[:,None],customdata=df.Status.to_numpy()[:,None],zmin=-.5,zmax=4.5,colorscale=[[0,'#b6c0ca'],[.2,'#b6c0ca'],[.2,'#c43c35'],[.4,'#c43c35'],[.4,'#d99424'],[.6,'#d99424'],[.6,'#7850a8'],[.8,'#7850a8'],[.8,'#37834e'],[1,'#37834e']],showscale=False,hovertemplate='Depth %{y:.2f}<br>%{customdata}<extra></extra>'),row=1,col=4)
 fig.update_xaxes(range=[-.5,.5],showticklabels=False,showgrid=False,zeroline=False,fixedrange=True,row=1,col=4)
 fig.update_yaxes(range=[depth_window[1],depth_window[0]],showline=True,linecolor='#737980',ticks='outside',tickfont=dict(size=10,color='#353b41'))
 fig.update_yaxes(title_text=f'Depth ({unit_depth})',title_standoff=5,row=1,col=1)
 fig.update_xaxes(title_text=None,type='log' if scale=='Logarithmic' else 'linear',range=[np.log10(a),np.log10(b)] if scale=='Logarithmic' else [a,b],side='top',gridcolor='#c9cdd1',zeroline=False,showline=True,linecolor='#737980',ticks='outside',tickfont=dict(size=10),row=1,col=3)
 fig.update_yaxes(showgrid=True,gridcolor='#d5d8dc',row=1,col=3)
 for ax in [fig.layout.xaxis,fig.layout.xaxis2,fig.layout.xaxis3,fig.layout.xaxis4]:
  left_edge,right_edge=ax.domain
  fig.add_shape(type='rect',xref='paper',yref='paper',x0=left_edge,x1=right_edge,y0=0,y1=1,line=dict(color='#92979d',width=.8),fillcolor='rgba(0,0,0,0)',layer='above')
 fig.update_layout(height=590,paper_bgcolor='#ffffff',plot_bgcolor='#ffffff',font=dict(family='Arial, sans-serif',color='#30353b',size=11),margin=dict(l=58,r=15,t=54,b=18),showlegend=False,dragmode=mode.lower(),hovermode='closest',uirevision=str((key,depth_window,mode)))
 for annotation in fig.layout.annotations: annotation.update(font=dict(size=11,color='#30353b'),y=1.07)
 st.plotly_chart(fig,use_container_width=True,config={'displaylogo':False,'scrollZoom':True})
 st.markdown('<div class="lr-trackhead"><b>QC:</b> <span style="color:#778694">■ Outside visible trace</span> &nbsp; <span style="color:#37834e">■ Recovered</span> &nbsp; <span style="color:#c43c35">■ Missing</span> &nbsp; <span style="color:#a66c17">■ Review</span> &nbsp; <span style="color:#7850a8">■ Interpolated</span> &nbsp;|&nbsp; Cyan = traced ink &nbsp;|&nbsp; <span style="color:#b043a1">··· Model estimate (not measured)</span></div>',unsafe_allow_html=True)

 if outside_n: st.caption(f'Visible trace: {visible_range}. Blank ends excluded from coverage and recovery.')
 with st.expander(f'Damaged intervals ({len(intervals)})'):
  if intervals:
   st.dataframe(pd.DataFrame(intervals).rename(columns={'top':f'Top ({unit_depth})','bottom':f'Bottom ({unit_depth})','samples':'Samples','estimated':'Estimated','status':'Status'}),hide_index=True,use_container_width=True)
  else: st.write('No missing or review intervals.')
 with st.expander('Data table / edit measurements'):
  st.caption('Enter a corrected physical value or remove an extracted value. Manual changes are explicitly labelled; validation metrics below use the original algorithm output only.')
  editable=df[['Depth','Value','Status','Evidence score']].copy(); edited=st.data_editor(editable,disabled=['Depth','Status','Evidence score'],num_rows='fixed',hide_index=True,use_container_width=True,key='edit'+hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()[:16]); changed=(~np.isclose(edited.Value,df.Value,equal_nan=True)) & ~outside.to_numpy(); export=df.copy(); export.loc[changed,'Value']=edited.loc[changed,'Value']; export.loc[changed,'Status']=np.where(edited.loc[changed,'Value'].isna(),'Manual removal','Manual correction')
with lab:
 st.markdown('### Reconstruct damaged intervals')
 st.warning('Model estimates are not measurements. Uncertainty bands are not field-calibrated.')
 with st.expander('Method & limitations'):
  st.write('Gaussian process regression estimates short gaps bracketed by measured samples. Abrupt geological changes may be missed. Use independent measurements for decisions.')
 g1,g2=st.columns([1,2])
 max_gap=g1.slider('Maximum missing interval (samples)',5,100,35,5,key='recovery_gap')
 holdout=g2.slider('Blind-test block length (samples)',5,50,20,5)
 st.caption(f'Sample spacing: {(z1-z0)/(n-1):.3f} {unit_depth}. Blank ends are excluded; long internal gaps remain unresolved.')
 @st.cache_data(show_spinner=False)
 def run_lab(data,max_gap,holdout,log):
  return reconstruct(data,max_gap,log),blind_test(data,holdout,log)
 with st.spinner('Fitting local models and hiding known blocks for validation…'):
  # The model uses observed samples only; ignore optional linear fills in df.
  lab_input=apply_policy(raw_df,threshold,0)
  estimates,blind=run_lab(lab_input,max_gap,holdout,scale=='Logarithmic')
 predicted=estimates.Prediction.notna()
 k1,k2,k3=st.columns(3)
 k1.metric('Model-estimated samples',int(predicted.sum()))
 k2.metric('Unresolved missing / review',int(estimates.Status.isin(['Missing','Review']).sum()))
 k3.metric('Original recovered samples',int(estimates.Observed.notna().sum()))
 lc,rc=st.columns([2,1])
 with lc:
  chart=go.Figure()
  chart.add_scatter(x=estimates['Model lower'],y=estimates.Depth,mode='lines',line=dict(width=0),name='Model interval lower',showlegend=False,connectgaps=False)
  chart.add_scatter(x=estimates['Model upper'],y=estimates.Depth,mode='lines',line=dict(width=0),fill='tonextx',fillcolor='rgba(132,100,190,.20)',name='Conditional 95% band',connectgaps=False)
  chart.add_scatter(x=estimates.Observed,y=estimates.Depth,mode='lines',line=dict(color='#087f78',width=2),name='Recovered from ink',connectgaps=False)
  chart.add_scatter(x=estimates.Prediction,y=estimates.Depth,mode='lines+markers',line=dict(color='#7952b3',dash='dot',width=2),marker=dict(size=3),name='Model estimate',connectgaps=False)
  chart.add_scatter(x=estimates['Linear baseline'],y=estimates.Depth,mode='lines',line=dict(color='#b7782c',dash='dash',width=1.5),name='Linear baseline',connectgaps=False)
  chart.update_yaxes(range=[z1,z0],title=f'Depth ({unit_depth})')
  chart.update_xaxes(title=f'{mnemonic} ({unit})',type='log' if scale=='Logarithmic' else 'linear')
  chart.update_layout(height=620,legend=dict(orientation='h',y=-.15),margin=dict(t=20,b=70,l=55,r=10),template='plotly_white')
  st.plotly_chart(chart,use_container_width=True,config={'displaylogo':False,'scrollZoom':True})
 with rc:
  st.markdown('**Blind gap challenge**')
  st.caption('Tests predictions against hidden recovered samples, not independent field truth.')
  if blind.empty:
   st.info('Not enough continuous measured samples to run a blind challenge.')
  else:
   gp=float(np.mean(np.abs(blind.Prediction-blind.Truth))); lin=float(np.mean(np.abs(blind.Linear-blind.Truth)))
   rmse=float(np.sqrt(np.mean((blind.Prediction-blind.Truth)**2)))
   covered=float(((blind.Truth>=blind.Lower)&(blind.Truth<=blind.Upper)).mean())
   st.metric('Model MAE',f'{gp:.3f} {unit}')
   st.metric('Linear baseline MAE',f'{lin:.3f} {unit}')
   st.metric('Model RMSE',f'{rmse:.3f} {unit}')
   st.metric('Empirical band coverage',f'{covered:.1%}')
   st.caption(f'{blind.Block.nunique()} hidden blocks / {len(blind)} samples. Tests use accepted raster values as proxy truth.')
   if covered<.90: st.warning('The model band undercovers these hidden measurements. Do not interpret it as a calibrated 95% interval.')
   if gp<lin: st.success('The model has lower MAE than linear interpolation in this challenge.')
   elif gp>lin: st.warning('Linear interpolation has lower MAE in this challenge. The model is not automatically superior.')
   else: st.info('Both methods have the same MAE in this challenge.')
   one=blind[blind.Block==blind.Block.iloc[0]]
   v=go.Figure()
   for col,label,colour in [('Truth','Hidden measurements','#203946'),('Prediction','Model','#7952b3'),('Linear','Linear','#b7782c')]:
    v.add_scatter(x=one.Depth,y=one[col],mode='lines',name=label,line=dict(color=colour))
   v.update_layout(height=250,template='plotly_white',margin=dict(l=35,r=5,t=10,b=45),legend=dict(orientation='h',y=-.25))
   st.plotly_chart(v,use_container_width=True,config={'displaylogo':False})
   st.download_button('Download blind test results',blind.to_csv(index=False),'blind_gap_test.csv','text/csv')
 if predicted.any():
  st.download_button('Download model estimates separately',estimates.loc[predicted].to_csv(index=False),'model_estimates_NOT_measurements.csv','text/csv',disabled=not confirmed)
 else:
  st.caption('No eligible bounded missing intervals for model estimation.')
 st.caption('Model predictions never enter the measurement LAS/CSV export. Existing optional linear fills remain explicitly labelled in the original CSV.')
qc_metrics=None
qc_reconstruction=None
qc_origin=None
with quality:
 st.markdown('### Compare against known measurements')
 st.caption('A matching reference is required for accuracy testing.')
 if is_demo and (roi!=default_roi or z0!=1500. or z1!=1650. or a!=0. or b!=150. or scale!='Linear' or unit_depth!='FT' or unit.upper()!='GAPI' or mnemonic.upper()!='GR'):
  reference=None
  st.warning('Sample calibration was changed. Reset the original sample calibration to use its built-in ground truth, or upload your own verified reference.')
 ref_upload=st.file_uploader('Optional reference LAS or CSV (same curve, well, depth datum and units)',['las','csv'],key='ref',disabled=not confirmed)
 if not confirmed: st.info('Confirm the detected calibration before reference validation.'); reference=None
 if not confirmed: ref_upload=None
 if ref_upload:
  try:
   if ref_upload.name.lower().endswith('.las'):
    import lasio
    las=lasio.read(io.StringIO(ref_upload.getvalue().decode('utf-8',errors='replace'))); options=[c.mnemonic for c in las.curves[1:]]; rc=st.selectbox('Reference LAS curve',options); st.caption(f'Reference units: depth {las.curves[0].unit}; curve {las.curves[rc].unit}. No automatic unit conversion.'); reference=pd.DataFrame({'Depth':las.index,'Value':las[rc]})
   else:
    table=pd.read_csv(ref_upload); dc=st.selectbox('Reference depth column',table.columns); vc=st.selectbox('Reference value column',table.columns,index=min(1,len(table.columns)-1)); reference=pd.DataFrame({'Depth':pd.to_numeric(table[dc],errors='coerce'),'Value':pd.to_numeric(table[vc],errors='coerce')})
   if not st.checkbox('I confirm the reference is depth-aligned and has matching curve units',key='refconfirm'+hashlib.sha256(ref_upload.getvalue()+signature.encode()).hexdigest()[:18]): reference=None
  except Exception as e: st.error(f'Reference could not be read: {e}'); reference=None
 if reference is not None:
  try:
   compared,m=compare(df,reference); qc_metrics=m; qc_origin='Synthetic reference' if is_demo and not ref_upload else 'User-confirmed reference'; st.caption('Synthetic ground truth' if is_demo and not ref_upload else 'User-supplied reference • alignment not independently verified'); cc=st.columns(4)
   for c,label,value in zip(cc,['MAE','RMSE','R²','Compared samples'],[f'{m["mae"]:.3f} {unit}',f'{m["rmse"]:.3f} {unit}',f'{m["r2"]:.5f}',f'{m["n"]:,} / {n:,}']): c.metric(label,value)
   vf=go.Figure(); vf.add_scatter(x=compared.Reference,y=compared.Depth,mode='lines',name='Reference',line=dict(color='#8b8b8b',width=3)); vf.add_scatter(x=compared.Value.where(compared.Status=='Recovered'),y=compared.Depth,mode='lines',name='Recovered',line=dict(color='#138e83',width=1.5),connectgaps=False); vf.update_yaxes(autorange='reversed',title=f'Depth ({unit_depth})'); vf.update_xaxes(title=unit); vf.update_layout(height=420,margin=dict(t=10,b=10,l=10,r=10)); st.plotly_chart(vf,use_container_width=True)
   st.caption('Metrics exclude missing, review, interpolated and manually edited samples. Reference is linearly interpolated to raster depths; only overlapping depths are compared.')
   # Score predictions separately on depths with missing source ink.
   valid=estimates.Prediction.notna() & compared.Reference.notna()
   if valid.any():
    st.markdown('#### Reconstruction error on eligible damaged intervals')
    st.caption('Separate from digitisation accuracy. Both estimates are compared with the matching reference at missing depths.')
    true=compared.loc[valid,'Reference']; pred=estimates.loc[valid,'Prediction']; linear=estimates.loc[valid,'Linear baseline']
    qc_reconstruction={'n':int(valid.sum()),'mae':float(np.mean(abs(pred-true))),'linear_mae':float(np.mean(abs(linear-true)))}
    q1,q2,q3=st.columns(3)
    q1.metric('Estimated points compared',int(valid.sum()))
    q2.metric('Model MAE',f'{np.mean(abs(pred-true)):.3f} {unit}')
    q3.metric('Linear baseline MAE',f'{np.mean(abs(linear-true)):.3f} {unit}')
  except ValueError as e: st.warning(str(e))
 else: st.info('No verified reference supplied. Recovery coverage and evidence scores are not numerical accuracy measurements.')
with delivery:
 st.markdown('### Download your recovered measurements')

 meta={'source':name,'sha256':digest,'roi_pixels':roi,'processed_raster_size':image.size,'depth_start':z0,'depth_end':z1,'depth_unit':unit_depth,'left_value':a,'right_value':b,'curve':mnemonic,'unit':unit,'scale':scale,'ink':color,'sensitivity':sensitivity,'max_jump':jump,'continuity':continuity,'minimum_evidence':threshold,'gap_samples':gap,'method':'continuity-constrained raster tracing v0.1','manual_edits':int(changed.sum())}
 meta.update({'rotation':rotation,'page':int(page),'calibration_confirmed':confirmed,'interface':'workbench v0.8.3','automatic_suggestions':hints,'exclude_blank_ends':exclude_blank,'outside_visible_trace_samples':outside_n,'visible_depth_range':[float(active_depth.iloc[0]),float(active_depth.iloc[-1])] if active_n else None,'coverage_within_visible_trace':float(coverage)})
 csv=export.to_csv(index=False).encode(); pic=io.BytesIO(); overlay(image,roi,df).save(pic,format='PNG'); c1,c2,c3,c4=st.columns(4); c1.download_button('Download CSV',csv,'logrevive.csv','text/csv',disabled=not confirmed); c2.download_button('Download LAS',las_text(export,mnemonic,unit,unit_depth,well),'logrevive.las','text/plain',disabled=not confirmed); c3.download_button('Download audit JSON',json.dumps(meta,indent=2),'audit.json','application/json',disabled=not confirmed); c4.download_button('Download trace overlay',pic.getvalue(),'trace.png','image/png')
 if not confirmed: st.info('Confirm the detected calibration to export numerical data.')
 st.caption('LAS contains values and nulls; keep the CSV and audit JSON to retain per-sample provenance. The overlay depicts automatic tracing, not manual edits. Not certified for operational interpretation.')

with project:
 st.markdown('<div class="lr-panel">▾ LogView dataset</div>',unsafe_allow_html=True)
 st.markdown(f'<div class="lr-summary"><dl><dt>Curve</dt><dd>{escape(mnemonic)}</dd><dt>Unit</dt><dd>{escape(unit)}</dd><dt>Depth</dt><dd>{z0:g}–{z1:g} {escape(unit_depth)}</dd><dt>Visible trace</dt><dd>{escape(visible_range)}</dd><dt>In trace</dt><dd>{active_n:,}</dd><dt>Outside</dt><dd>{outside_n:,}</dd><dt>Gaps</dt><dd>{len(intervals)}</dd></dl></div>',unsafe_allow_html=True)
 with st.expander('About'):
  st.write('Research prototype. Single- and multi-curve digitisation and Gaussian-process estimates. Not certified for operational interpretation.')


with properties:
 st.markdown('<div class="lr-panel">▾ Copilot · LogView</div>',unsafe_allow_html=True)
 with st.expander('LogRevive assistant',expanded=True):
  history_key='copilot_history_'+copilot_id
  history=st.session_state.get(history_key,[])
  toolbar,settings=st.columns([1,1])
  with settings.popover('AI settings'):
   provider_key=st.text_input('OpenAI API key',type='password',key='copilot_provider_key',help='Your own key, used only for this session. API usage is billed by the provider.')
   consent=st.checkbox('Allow sending chat and derived log statistics to OpenAI',key='copilot_provider_consent',help='No scan, raw measurements or filenames are sent automatically. Do not enter confidential details in chat.')
   st.caption('Model: GPT-4.1 mini. Local mode needs no key.')
   if st.button('Clear conversation',key='copilot_clear'):
    st.session_state[history_key]=[]
    st.rerun()
  model_enabled=bool(provider_key.strip() and consent)
  toolbar.markdown('<div class="lr-chatmode">'+('● AI mode enabled' if model_enabled else '● Local mode')+'</div>',unsafe_allow_html=True)
  with st.container(height=280,border=True):
   st.markdown('<div class="lr-chat assistant">Hi! I can inspect your active log, find damaged intervals, navigate depths and explain recovery results.</div>',unsafe_allow_html=True)
   for question,answer in history[-5:]:
    st.markdown('<div class="lr-chat user">'+escape(question).replace('\n','<br>')+'</div>',unsafe_allow_html=True)
    st.markdown('<div class="lr-chat assistant">'+escape(answer).replace('\n','<br>')+'</div>',unsafe_allow_html=True)
  with st.form('copilot_command',clear_on_submit=True,border=False):
   command=st.text_input('Message',placeholder='Ask about this log…',label_visibility='collapsed',max_chars=1200)
   send=st.form_submit_button('Send',use_container_width=True)
  observed=int(lab_input.Status.eq('Recovered').sum())
  predicted_count=int(estimates.Prediction.notna().sum())
  unresolved=int(lab_input.Status.isin(['Missing','Review']).sum())-predicted_count
  summary=f'{mnemonic} ({unit}) · {z0:g}–{z1:g} {unit_depth}. visible trace {visible_range}; {observed:,}/{active_n:,} samples recovered from ink ({observed/max(1,active_n):.1%}); {outside_n:,} blank-end samples excluded; {len(intervals)} damaged/review intervals; {predicted_count} model estimates; {unresolved} unresolved. Estimates are not measurements.'
  accuracy='No matching confirmed reference. Coverage is not accuracy. Upload a reference in QC / Validate.'
  if qc_metrics is not None:
   accuracy=f'{qc_origin}: MAE {qc_metrics["mae"]:.3f} {unit}, RMSE {qc_metrics["rmse"]:.3f} {unit}, R² {qc_metrics["r2"]:.5f}; {qc_metrics["n"]:,} compared samples. Digitisation only.'
   if qc_reconstruction is not None:
    accuracy+=f' Gap estimate MAE {qc_reconstruction["mae"]:.3f} {unit} vs linear {qc_reconstruction["linear_mae"]:.3f} {unit}, {qc_reconstruction["n"]} points.'
  gap_lines=[f'Gap {i+1}: {v["top"]:.2f}–{v["bottom"]:.2f} {unit_depth}; {v["estimated"]}/{v["samples"]} estimated.' for i,v in enumerate(intervals)]
  report='\n'.join(['LOGREVIVE QC SUMMARY',f'Source: {name}',summary,accuracy,'Damaged intervals:',*gap_lines,'Research prototype. Model estimates are not measurements.'])
  if send and command.strip():
   kind,value=local_intent(command,history)
   model_reply=''
   if model_enabled and kind not in ('greeting','thanks'):
    context={'curve':mnemonic,'curve_unit':unit,'depth_range':[z0,z1],'depth_unit':unit_depth,'summary':summary,'accuracy':accuracy,'gaps':gap_lines[:30],'gap_count':len(intervals),'max_gap_samples':main_gap,'selected_view':nav,'estimates_visible':show_predictions}
    with st.spinner('Thinking…'):
     planned,pv,model_reply=model_plan(provider_key.strip(),command,history,context)
    if planned=='provider_error':
     if kind=='help': kind='provider_error'
    else: kind,value=planned,pv
   response=HELP; execute=False
   if kind=='greeting': response='Hello! I can help you inspect this well log, recover missing sections and check the results. What would you like to do?'
   elif kind=='thanks': response='You’re welcome. Ask me about another interval whenever you like.'
   elif kind=='answer': response=model_reply
   elif kind=='provider_error': response=model_reply
   elif kind=='explain': response='Green values are recovered from visible ink. Purple model estimates fill eligible missing intervals using nearby recovered data and Gaussian process regression. They are predictions, not original measurements.'
   elif kind=='summary': response=summary
   elif kind=='accuracy': response=accuracy
   elif kind=='gaps': response=('\n\n'.join(gap_lines[:12])+(f'\n\n{len(gap_lines)-12} more intervals in the QC report.' if len(gap_lines)>12 else '')) if gap_lines else 'No damaged or review intervals detected.'
   elif kind=='report': response='QC report prepared from current results. Use Download QC report below.'
   elif kind=='gap':
    if 1<=value<=len(intervals): response=f'Gap {value} selected. Open LogView to inspect.'; execute=True
    else: response=f'Choose a gap between 1 and {len(intervals)}.' if intervals else 'No gaps detected.'
   elif kind=='full': response='Full depth interval selected in LogView.'; execute=True
   elif kind=='depth':
    if z0<=value[0]<value[1]<=z1: response=f'Depth interval {value[0]:g}–{value[1]:g} {unit_depth} selected in LogView.'; execute=True
    else: response=f'Choose an increasing range within {z0:g}–{z1:g} {unit_depth}.'
   elif kind=='show':
    response=f'{predicted_count} model estimates visible in LogView.' if value else 'Model estimates hidden in LogView. Measurements unchanged.'
    execute=True
   elif kind=='limit':
    if 5<=value<=100 and value%5==0: response=f'Maximum gap set to {value} samples. Recovery will be recomputed.'; execute=True
    else: response='Choose 5–100 samples in multiples of 5.'
   st.session_state[history_key]=(history+[(command[:1200],response)])[-12:]
   if execute: st.session_state['copilot_pending']=(copilot_id,kind,value)
   st.rerun()
  st.download_button('Download QC report',report,'logrevive_qc.txt','text/plain',key='copilot_report')
  with st.popover('Examples'):
   st.write('Where are the missing intervals?')
   st.write('Zoom into the second gap.')
   st.write('How accurate is the reconstruction?')
   st.write('Show the entire log.')
