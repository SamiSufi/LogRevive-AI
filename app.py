import io, hashlib, json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image, ImageOps, ImageDraw
from engine import demo, trace, apply_policy, compare, overlay, las_text

st.set_page_config(page_title='LogRevive | Well log studio',page_icon='◫',layout='wide',initial_sidebar_state='collapsed')
st.markdown("""<style>
.block-container{max-width:1550px;padding-top:4.2rem;padding-bottom:2rem}
header[data-testid="stHeader"]{background:#f7f8fa;}
.lr-mast{background:#162c3b;border-radius:8px;padding:24px 30px;color:#ffffff;display:flex;justify-content:space-between;align-items:center;gap:20px;margin-bottom:14px;border-left:6px solid #36b7a7}
.lr-brand{font-size:12px;letter-spacing:.16em;font-weight:700;color:#a9d9d4}
.lr-title{font-size:32px;line-height:1.2;font-weight:650;letter-spacing:-.04em;margin:8px 0}
.lr-desc{font-size:14px;color:#d5e2e8}
.lr-version{font-family:monospace;font-size:11px;letter-spacing:.12em;white-space:nowrap;border:1px solid #617581;border-radius:4px;padding:8px 10px;color:#d5e2e8}
.lr-section{font-size:11px;letter-spacing:.12em;text-transform:uppercase;font-weight:700;color:#55717c;margin:8px 0 3px}
.lr-note{font-size:13px;color:#506672;line-height:1.5}
div[data-testid="stMetric"]{background:#fff;border:1px solid #dbe2e5;border-radius:5px;padding:11px 14px}
div[data-testid="stMetricValue"]{font-variant-numeric:tabular-nums;font-size:1.8rem}
div[data-testid="stTabs"] button[data-baseweb="tab"]{font-weight:600;font-size:14px;padding:12px 16px}
div[data-testid="stTabs"] [data-baseweb="tab-list"]{gap:10px;border-bottom:1px solid #d7dfe3}
div[data-testid="stFileUploader"] section{border:1px dashed #94a8b2}
@media(max-width:700px){.lr-mast{padding:18px;align-items:flex-start;flex-direction:column}.lr-title{font-size:25px}.block-container{padding-top:3.8rem}}
</style>""",unsafe_allow_html=True)
st.markdown("""<div class="lr-mast"><div><div class="lr-brand">LOGREVIVE / SUBSURFACE DATA STUDIO</div><div class="lr-title">Well log digitisation</div><div class="lr-desc">Turn scanned paper curves into reviewable depth-indexed measurements.</div></div><div class="lr-version">WORKSTATION 02 · PROTOTYPE</div></div>""",unsafe_allow_html=True)

with st.container(border=True):
 source_col, option_col=st.columns([2,3],vertical_alignment='center')
 with source_col:
  source=st.radio('Choose a source',['Try sample log','Upload a well log'],horizontal=True)
 with option_col:
  if source=='Try sample log':
   damaged=st.toggle('Show damaged paper log',True)
   st.caption('Sample log: simulated gamma ray, with known reference values.')
  else:
   upload=st.file_uploader('Upload scanned log (PDF, TIFF, PNG or JPG)',['png','jpg','jpeg','tif','tiff','pdf'])
if source=='Try sample log':
 image,reference,default_roi=demo(damaged=damaged); name='Synthetic GR benchmark'; digest=hashlib.sha256(image.tobytes()).hexdigest()
 page=1; rotation=0
else:
 if upload is None:
  st.info('Choose a scan above, or select Try sample log to see the digitisation process without uploading anything.')
  st.stop()
 name=upload.name; raw=upload.getvalue(); digest=hashlib.sha256(raw).hexdigest(); reference=None; page=1
 try:
  with st.expander('Page and image orientation'):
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

studio, calibration, quality, delivery=st.tabs(['01  Digitisation studio','02  Calibrate & tune','03  Accuracy check','04  Export data'])
is_demo=source=='Try sample log'
key=digest[:12]+str(image.size)+str(page)+str(rotation)
with calibration:
 st.markdown('### Define the measurement scale')
 st.caption('Select one straight, unwrapped curve. Match the rectangle to the track borders and known depth marks on the scan.')
 c_img,c_set=st.columns([1,1],gap='large')
 with c_set:
  xs=st.slider('Left and right edges of the curve track',0,image.width-1,(default_roi[0],default_roi[2]),key='x'+key)
  ys=st.slider('Top and bottom depth marks',0,image.height-1,(default_roi[1],default_roi[3]),key='y'+key)
  roi=(xs[0],ys[0],xs[1],ys[1])
  a1,a2,a3=st.columns([2,2,1])
  z0=a1.number_input('Top depth',value=1500. if is_demo else 0.,key='z0'+key)
  z1=a2.number_input('Bottom depth',value=1650. if is_demo else 100.,key='z1'+key)
  unit_depth=a3.selectbox('Depth unit',['FT','M'],key='du'+key)
  b1,b2,b3=st.columns(3)
  a=b1.number_input('Left scale value',value=0.,key='a'+key)
  b=b2.number_input('Right scale value',value=150.,key='b'+key)
  scale=b3.selectbox('Track scale',['Linear','Logarithmic'],key='scale'+key)
  c1,c2,c3=st.columns(3)
  mnemonic=c1.text_input('Curve mnemonic','GR',key='mn'+key)
  unit=c2.text_input('Curve unit','GAPI',key='unit'+key)
  color=c3.selectbox('Curve ink',['Green','Black / dark','Red','Blue'],index=0 if is_demo else 1,key='ink'+key)
  well=st.text_input('Well name',name,key='well'+key)
  with st.expander('Advanced extraction settings'):
   sensitivity=st.slider('Ink sensitivity',0,100,65)
   jump=st.slider('Maximum curve movement (working pixels / row)',1,50,18)
   continuity=st.slider('Continuity penalty',0.0,.4,.09,.01)
   threshold=st.slider('Minimum evidence score',0.,1.,.35,.05)
   gap=st.slider('Fill short missing gaps (samples; optional)',0,50,0)
   st.caption('Evidence score is a heuristic, not a probability. Filled gaps are labelled as interpolated.')
  calibrated=st.checkbox('I have checked the track borders, depth marks and units against the original scan',key='confirm'+hashlib.sha256(repr((key,roi,z0,z1,a,b,unit_depth,unit,scale,mnemonic)).encode()).hexdigest()[:16],value=is_demo)
 with c_img:
  preview=image.copy(); ImageDraw.Draw(preview).rectangle(roi,outline=(20,140,240),width=3)
  st.image(preview,caption='Full scan · blue outline marks the chosen track',width=470)
 st.caption('Go back to Digitisation studio after calibration to inspect the extracted curve. Review all measurements before operational use.')

if not calibrated:
 with studio:
  st.info('Open Calibrate & tune, match the scan to its original depth and value scale, then confirm calibration. This prevents uncalibrated values from being presented as measurements.')
 st.stop()


@st.cache_data(show_spinner=False)
def cached_trace(png,roi,z0,z1,a,b,color,sensitivity,jump,continuity,scale):
 return trace(Image.open(io.BytesIO(png)),roi,z0,z1,a,b,color,sensitivity,jump,continuity,scale)
buf=io.BytesIO(); image.save(buf,format='PNG')
try:
 with st.spinner('Tracing ink evidence through depth…'):
  raw_df=cached_trace(buf.getvalue(),roi,z0,z1,a,b,color,sensitivity,jump,continuity,scale); df=apply_policy(raw_df,threshold,gap)
except ValueError as e: st.error(str(e)); st.stop()

n=len(df); counts=df.Status.value_counts()
auto_image=overlay(image,roi,df)
box=(roi[0],roi[1],roi[2]+1,roi[3]+1)
original_track=image.crop(box); overlay_track=auto_image.crop(box)
with studio:
 st.markdown('### Scan → traced ink → digital measurements')
 st.caption(f'{name}  ·  {mnemonic} ({unit})  ·  {z0:g}–{z1:g} {unit_depth}  ·  {"Synthetic sample" if is_demo else "User-calibrated scan"}')
 k1,k2,k3,k4=st.columns(4)
 k1.metric('Recovered from ink',f'{counts.get("Recovered",0)/n:.1%}',help='Share of depth samples with accepted raster evidence; not measurement accuracy.')
 k2.metric('Missing ink',f'{counts.get("Missing",0):,}',help='No accepted ink trace at these depths.')
 k3.metric('Needs review',f'{counts.get("Review",0):,}',help='Detected trace failed the selected evidence threshold.')
 k4.metric('Interpolated',f'{counts.get("Interpolated",0):,}',help='Optional estimates, not original measurements.')
 st.markdown('<div class="lr-section">Linked-depth comparison</div><div class="lr-note">The three tracks share the same vertical depth scale. Zoom or pan to inspect a section of the log. Gaps are retained unless you explicitly enable interpolation.</div>',unsafe_allow_html=True)
 fig=make_subplots(rows=1,cols=3,shared_yaxes=True,horizontal_spacing=.045,column_widths=[.31,.31,.38],subplot_titles=['A · Original paper','B · Detected ink','C · Digital curve'])
 for col,pic in [(1,original_track),(2,overlay_track)]:
  fig.add_trace(go.Scatter(x=[0,1],y=[z0,z1],mode='markers',marker=dict(opacity=0),hoverinfo='skip',showlegend=False),row=1,col=col)
  suffix='' if col==1 else str(col)
  fig.add_layout_image(dict(source=pic,xref='x'+suffix,yref='y'+suffix,x=0,y=z0,sizex=1,sizey=z1-z0,xanchor='left',yanchor='top',sizing='stretch',layer='below'))
  fig.update_xaxes(range=[0,1],showticklabels=False,showgrid=False,zeroline=False,fixedrange=True,row=1,col=col)
  fig.update_yaxes(showgrid=False,zeroline=False,row=1,col=col)
 fig.add_trace(go.Scatter(x=df.Value.where(df.Status=='Recovered'),y=df.Depth,mode='lines+markers',marker=dict(size=2,color='#007f77'),line=dict(color='#007f77',width=1.7),name='Recovered',connectgaps=False,hovertemplate='Depth %{y:.2f} '+unit_depth+'<br>Value %{x:.3f} '+unit+'<extra>Recovered</extra>'),row=1,col=3)
 fig.add_trace(go.Scatter(x=df.Value.where(df.Status=='Interpolated'),y=df.Depth,mode='markers',marker=dict(color='#c27b25',size=5),name='Interpolated'),row=1,col=3)
 missing=df.Status.isin(['Missing','Review']).to_numpy()
 edges=np.flatnonzero(np.diff(np.r_[False,missing,False]))
 for start,end in list(zip(edges[::2],edges[1::2]))[:250]:
  step=(z1-z0)/max(1,n-1); lo=max(z0,float(df.Depth.iloc[start])-step/2); hi=min(z1,float(df.Depth.iloc[end-1])+step/2)
  fig.add_hrect(y0=lo,y1=hi,fillcolor='#e9ad58',opacity=.20,line_width=0,layer='below',row=1,col=3)
 fig.update_yaxes(range=[z1,z0],showline=True,linecolor='#d7dfe3')
 fig.update_yaxes(title_text=f'Depth ({unit_depth})',row=1,col=1)
 fig.update_xaxes(title_text=f'{mnemonic} ({unit})',type='log' if scale=='Logarithmic' else 'linear',range=[np.log10(a),np.log10(b)] if scale=='Logarithmic' else [a,b],side='top',gridcolor='#dce5e9',zeroline=False,row=1,col=3)
 fig.update_layout(height=660,paper_bgcolor='#ffffff',plot_bgcolor='#f6f8fa',font=dict(color='#263f4c',size=12),margin=dict(l=55,r=20,t=70,b=45),showlegend=False,dragmode='zoom',hovermode='closest')
 st.plotly_chart(fig,use_container_width=True,config={'displaylogo':False,'scrollZoom':True})
 st.caption('Original: scanned track. Detected: cyan = accepted trace, orange = review. Digital: green = recovered curve, amber dots = interpolated values, pale amber intervals = missing or review (first 250 intervals highlighted).')

 with st.expander('Inspect or correct individual measurements'):
  st.caption('Enter a corrected physical value or remove an extracted value. Manual changes are explicitly labelled; validation metrics below use the original algorithm output only.')
  editable=df[['Depth','Value','Status','Evidence score']].copy(); edited=st.data_editor(editable,disabled=['Depth','Status','Evidence score'],num_rows='fixed',hide_index=True,use_container_width=True,key='edit'+hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()[:16]); changed=~(np.isclose(edited.Value,df.Value,equal_nan=True)); export=df.copy(); export.loc[changed,'Value']=edited.loc[changed,'Value']; export.loc[changed,'Status']=np.where(edited.loc[changed,'Value'].isna(),'Manual removal','Manual correction')
with quality:
 st.markdown('### Compare against known measurements')
 st.caption('Accuracy can only be calculated against a matching reference. Coverage alone does not establish accuracy.')
 if is_demo and (roi!=default_roi or z0!=1500. or z1!=1650. or a!=0. or b!=150. or scale!='Linear' or unit_depth!='FT' or unit.upper()!='GAPI' or mnemonic.upper()!='GR'):
  reference=None
  st.warning('Sample calibration was changed. Reset the original sample calibration to use its built-in ground truth, or upload your own verified reference.')
 ref_upload=st.file_uploader('Optional reference LAS or CSV (same curve, well, depth datum and units)',['las','csv'],key='ref')
 if ref_upload:
  try:
   if ref_upload.name.lower().endswith('.las'):
    import lasio
    las=lasio.read(io.StringIO(ref_upload.getvalue().decode('utf-8',errors='replace'))); options=[c.mnemonic for c in las.curves[1:]]; rc=st.selectbox('Reference LAS curve',options); st.caption(f'Reference units: depth {las.curves[0].unit}; curve {las.curves[rc].unit}. No automatic unit conversion.'); reference=pd.DataFrame({'Depth':las.index,'Value':las[rc]})
   else:
    table=pd.read_csv(ref_upload); dc=st.selectbox('Reference depth column',table.columns); vc=st.selectbox('Reference value column',table.columns,index=min(1,len(table.columns)-1)); reference=pd.DataFrame({'Depth':pd.to_numeric(table[dc],errors='coerce'),'Value':pd.to_numeric(table[vc],errors='coerce')})
   if not st.checkbox('I confirm the reference is depth-aligned and has matching curve units'): reference=None
  except Exception as e: st.error(f'Reference could not be read: {e}'); reference=None
 if reference is not None:
  try:
   compared,m=compare(df,reference); st.caption('Synthetic ground truth' if is_demo and not ref_upload else 'User-supplied reference • alignment not independently verified'); cc=st.columns(4)
   for c,label,value in zip(cc,['MAE','RMSE','R²','Compared samples'],[f'{m["mae"]:.3f} {unit}',f'{m["rmse"]:.3f} {unit}',f'{m["r2"]:.5f}',f'{m["n"]:,} / {n:,}']): c.metric(label,value)
   vf=go.Figure(); vf.add_scatter(x=compared.Reference,y=compared.Depth,mode='lines',name='Reference',line=dict(color='#8b8b8b',width=3)); vf.add_scatter(x=compared.Value.where(compared.Status=='Recovered'),y=compared.Depth,mode='lines',name='Recovered',line=dict(color='#138e83',width=1.5),connectgaps=False); vf.update_yaxes(autorange='reversed',title=f'Depth ({unit_depth})'); vf.update_xaxes(title=unit); vf.update_layout(height=420,margin=dict(t=10,b=10,l=10,r=10)); st.plotly_chart(vf,use_container_width=True)
   st.caption('Metrics exclude missing, review, interpolated and manually edited samples. Reference is linearly interpolated to raster depths; only overlapping depths are compared.')
  except ValueError as e: st.warning(str(e))
 else: st.info('No verified reference supplied. Recovery coverage and evidence scores are not numerical accuracy measurements.')
with delivery:
 st.markdown('### Download your recovered measurements')
 st.caption('Use LAS for petrophysical software, CSV for spreadsheet analysis, and the audit files to preserve traceability.')
 meta={'source':name,'sha256':digest,'roi_pixels':roi,'processed_raster_size':image.size,'depth_start':z0,'depth_end':z1,'depth_unit':unit_depth,'left_value':a,'right_value':b,'curve':mnemonic,'unit':unit,'scale':scale,'ink':color,'sensitivity':sensitivity,'max_jump':jump,'continuity':continuity,'minimum_evidence':threshold,'gap_samples':gap,'method':'continuity-constrained raster tracing v0.1','manual_edits':int(changed.sum())}
 meta.update({'rotation':rotation,'page':int(page),'calibration_confirmed':calibrated,'interface':'studio v0.2'})
 csv=export.to_csv(index=False).encode(); pic=io.BytesIO(); overlay(image,roi,df).save(pic,format='PNG'); c1,c2,c3,c4=st.columns(4); c1.download_button('Download CSV',csv,'logrevive.csv','text/csv'); c2.download_button('Download LAS',las_text(export,mnemonic,unit,unit_depth,well),'logrevive.las','text/plain'); c3.download_button('Download audit JSON',json.dumps(meta,indent=2),'audit.json','application/json'); c4.download_button('Download trace overlay',pic.getvalue(),'trace.png','image/png')
 st.caption('LAS contains values and nulls; keep the CSV and audit JSON to retain per-sample provenance. The overlay depicts automatic tracing, not manual edits. Not certified for operational interpretation.')
 st.markdown('**Field-data candidate:** [Kansas Geological Survey, API 15-011-20285](https://chasm.kgs.ku.edu/ords/qualified.well_page.DisplayWell?f_kid=1002887261) provides a TIFF log and LAS records for the same well. Match the actual curve, logging run and calibration before validation.')
st.divider()
st.caption('LOGREVIVE AI  /  Computer vision research prototype · Single-curve tracing · Not a trained neural network · No certified field accuracy')
