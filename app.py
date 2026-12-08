import io, hashlib, json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from PIL import Image, ImageOps, ImageDraw
from engine import demo, trace, apply_policy, compare, overlay, las_text

st.set_page_config(page_title='LogRevive | Raster to reservoir data',page_icon='📈',layout='wide')
st.markdown('''<style>.block-container{max-width:1450px;padding-top:2rem} [data-testid="stMetric"]{border:1px solid #94a3b844;border-radius:12px;padding:14px} .eyebrow{letter-spacing:.18em;font-size:.75rem;color:#16857d;font-weight:700}</style>''',unsafe_allow_html=True)
st.markdown('<div class="eyebrow">SUBSURFACE DATA RECOVERY / RESEARCH PROTOTYPE 01</div>',unsafe_allow_html=True)
st.title('LogRevive AI')
st.write('Recover legacy well-log curves. Inspect the evidence. Preserve what is known — and what is not.')
st.caption('Version 0.1 • Computer vision + continuity-constrained curve tracing; not a trained neural network.')
with st.sidebar:
 st.header('01 / Source')
 source=st.radio('Input',['Built-in benchmark','Upload scan'])
 if source=='Built-in benchmark':
  damaged=st.toggle('Simulate aged scan and missing ink',True); image,reference,default_roi=demo(damaged=damaged); name='Synthetic GR benchmark'; digest=hashlib.sha256(image.tobytes()).hexdigest(); st.caption('Synthetic, known ground truth. Not a field well.')
 else:
  upload=st.file_uploader('Raster log or PDF',['png','jpg','jpeg','tif','tiff','pdf'])
  if upload is None: st.info('Upload a scan to begin.'); st.stop()
  name=upload.name; raw=upload.getvalue(); digest=hashlib.sha256(raw).hexdigest(); reference=None
  try:
   if name.lower().endswith('.pdf'):
    import fitz
    with fitz.open(stream=raw,filetype='pdf') as doc:
     page=st.number_input('PDF page',1,len(doc),1); p=doc[int(page)-1]; scale=min(2.,2400/max(p.rect.width,p.rect.height)); pix=p.get_pixmap(matrix=fitz.Matrix(scale,scale),alpha=False); image=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
   else:
    with Image.open(io.BytesIO(raw)) as im:
     if getattr(im,'n_frames',1)>1: im.seek(int(st.number_input('TIFF page',1,im.n_frames,1))-1)
     image=ImageOps.exif_transpose(im).convert('RGB'); image.thumbnail((2200,3200))
   rotation=st.selectbox('Rotate scan',[0,90,180,270]); image=image.rotate(rotation,expand=True); default_roi=(int(image.width*.1),int(image.height*.1),int(image.width*.9),int(image.height*.9))
  except Exception as e: st.error(f'Unable to read source: {e}'); st.stop()
 st.header('02 / Calibration')
 st.caption('Select the track boundaries and exact depth endpoints. Values refer to the left and right track edges, even if reversed.')
 key=digest[:12]+str(image.size)+str(default_roi)+(str(rotation) if source=='Upload scan' else '')+(str(page) if source=='Upload scan' and name.lower().endswith('.pdf') else '')
 if min(image.size)<3: st.error('Scan is too small.'); st.stop()
 xs=st.slider('Track X pixels',0,image.width-1,(default_roi[0],default_roi[2]),key='x'+key)
 ys=st.slider('Depth Y pixels',0,image.height-1,(default_roi[1],default_roi[3]),key='y'+key)
 roi=(xs[0],ys[0],xs[1],ys[1]); unit_depth=st.selectbox('Depth unit',['FT','M']); z0=st.number_input('Depth at top',value=1500.0 if source=='Built-in benchmark' else 0.,key='z0'+key); z1=st.number_input('Depth at bottom',value=1650.0 if source=='Built-in benchmark' else 100.,key='z1'+key)
 a=st.number_input('Value at left edge',value=0.); b=st.number_input('Value at right edge',value=150.); scale=st.selectbox('Track scale',['Linear','Logarithmic']); mnemonic=st.text_input('Curve mnemonic','GR'); unit=st.text_input('Curve unit','GAPI'); well=st.text_input('Well name',name)
 st.header('03 / Extraction')
 color=st.selectbox('Ink color',['Green','Black / dark','Red','Blue'],index=0 if source=='Built-in benchmark' else 1,key='ink'+key)
 sensitivity=st.slider('Ink sensitivity',0,100,65); jump=st.slider('Maximum horizontal movement (working pixels / row)',1,50,18); continuity=st.slider('Continuity penalty',0.0,.4,.09,.01); threshold=st.slider('Minimum evidence score',0.,1.,.35,.05); gap=st.slider('Fill missing gaps (samples; optional)',0,50,0)
 st.caption('Evidence is a heuristic, not a calibrated probability. Gap filling never overwrites recovered samples or review flags.')

st.subheader('01  Calibrate your source')
preview=image.copy(); ImageDraw.Draw(preview).rectangle(roi,outline=(20,140,240),width=3)
l,r=st.columns([1,1]); l.image(preview,caption='Original raster • blue rectangle = calibrated track',width=450); r.markdown(f'**Source:** {name}\n\n**Raster:** {image.width} × {image.height} px\n\n**Depth:** {z0:g} to {z1:g} {unit_depth}\n\n**Track:** {a:g} to {b:g} {unit} ({scale.lower()})')
r.warning('Ensure the scan is straight, has a uniform depth scale, and contains one isolated, unwrapped curve. Incorrect calibration produces incorrect measurements.')
@st.cache_data(show_spinner=False)
def cached_trace(png,roi,z0,z1,a,b,color,sensitivity,jump,continuity,scale):
 return trace(Image.open(io.BytesIO(png)),roi,z0,z1,a,b,color,sensitivity,jump,continuity,scale)
buf=io.BytesIO(); image.save(buf,format='PNG')
try:
 with st.spinner('Tracing ink evidence through depth…'):
  raw_df=cached_trace(buf.getvalue(),roi,z0,z1,a,b,color,sensitivity,jump,continuity,scale); df=apply_policy(raw_df,threshold,gap)
except ValueError as e: st.error(str(e)); st.stop()

st.subheader('02  Recovery & evidence review')
n=len(df); counts=df.Status.value_counts(); cols=st.columns(4)
for c,status in zip(cols,['Recovered','Missing','Review','Interpolated']): c.metric(status,f'{counts.get(status,0)/n:.1%}',f'{counts.get(status,0)} samples',delta_color='off')
left,right=st.columns(2)
left.image(overlay(image,roi,df),caption='Cyan = recovered trace; orange = review; gaps not drawn',width=450)
fig=go.Figure(); fig.add_trace(go.Scatter(x=df.Value.where(df.Status=='Recovered'),y=df.Depth,mode='lines+markers',marker=dict(size=2),name='Recovered',line=dict(color='#138e83',width=2),connectgaps=False)); fig.add_trace(go.Scatter(x=df.Value.where(df.Status=='Interpolated'),y=df.Depth,mode='markers',marker=dict(size=5,color='#d28b25'),name='Interpolated'))
fig.update_yaxes(autorange='reversed',title=f'Depth ({unit_depth})'); fig.update_xaxes(title=f'{mnemonic} ({unit})',type='log' if scale=='Logarithmic' else 'linear'); fig.update_layout(height=650,margin=dict(l=10,r=10,t=15,b=10),legend=dict(orientation='h')); right.plotly_chart(fig,use_container_width=True)
with st.expander('Review depth-by-depth evidence and correct individual samples'):
 st.caption('Enter a corrected physical value or remove an extracted value. Manual changes are explicitly labelled; validation metrics below use the original algorithm output only.')
 editable=df[['Depth','Value','Status','Evidence score']].copy(); edited=st.data_editor(editable,disabled=['Depth','Status','Evidence score'],num_rows='fixed',hide_index=True,use_container_width=True,key='edit'+hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()[:16]); changed=~(np.isclose(edited.Value,df.Value,equal_nan=True)); export=df.copy(); export.loc[changed,'Value']=edited.loc[changed,'Value']; export.loc[changed,'Status']=np.where(edited.loc[changed,'Value'].isna(),'Manual removal','Manual correction')

st.subheader('03  Validate against reference measurements')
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
  compared,m=compare(df,reference); st.caption('Synthetic ground truth' if source=='Built-in benchmark' and not ref_upload else 'User-supplied reference • alignment not independently verified'); cc=st.columns(4)
  for c,label,value in zip(cc,['MAE','RMSE','R²','Compared samples'],[f'{m["mae"]:.3f} {unit}',f'{m["rmse"]:.3f} {unit}',f'{m["r2"]:.5f}',f'{m["n"]:,} / {n:,}']): c.metric(label,value)
  vf=go.Figure(); vf.add_scatter(x=compared.Reference,y=compared.Depth,mode='lines',name='Reference',line=dict(color='#8b8b8b',width=3)); vf.add_scatter(x=compared.Value.where(compared.Status=='Recovered'),y=compared.Depth,mode='lines',name='Recovered',line=dict(color='#138e83',width=1.5),connectgaps=False); vf.update_yaxes(autorange='reversed',title=f'Depth ({unit_depth})'); vf.update_xaxes(title=unit); vf.update_layout(height=420,margin=dict(t=10,b=10,l=10,r=10)); st.plotly_chart(vf,use_container_width=True)
  st.caption('Metrics exclude missing, review, interpolated and manually edited samples. Reference is linearly interpolated to raster depths; only overlapping depths are compared.')
 except ValueError as e: st.warning(str(e))
else: st.info('No verified reference supplied. Recovery coverage and evidence scores are not numerical accuracy measurements.')

st.subheader('04  Export with provenance')
meta={'source':name,'sha256':digest,'roi_pixels':roi,'processed_raster_size':image.size,'depth_start':z0,'depth_end':z1,'depth_unit':unit_depth,'left_value':a,'right_value':b,'curve':mnemonic,'unit':unit,'scale':scale,'ink':color,'sensitivity':sensitivity,'max_jump':jump,'continuity':continuity,'minimum_evidence':threshold,'gap_samples':gap,'method':'continuity-constrained raster tracing v0.1','manual_edits':int(changed.sum())}
if source=='Upload scan': meta.update({'rotation':rotation,'page':int(page) if name.lower().endswith('.pdf') else None})
csv=export.to_csv(index=False).encode(); pic=io.BytesIO(); overlay(image,roi,df).save(pic,format='PNG'); c1,c2,c3,c4=st.columns(4); c1.download_button('Download CSV',csv,'logrevive.csv','text/csv'); c2.download_button('Download LAS',las_text(export,mnemonic,unit,unit_depth,well),'logrevive.las','text/plain'); c3.download_button('Download audit JSON',json.dumps(meta,indent=2),'audit.json','application/json'); c4.download_button('Download trace overlay',pic.getvalue(),'trace.png','image/png')
st.caption('LAS contains values and nulls; keep the CSV and audit JSON to retain per-sample provenance. The overlay depicts automatic tracing, not manual edits. Not certified for operational interpretation.')
st.markdown('**Field-data candidate:** [Kansas Geological Survey, API 15-011-20285](https://chasm.kgs.ku.edu/ords/qualified.well_page.DisplayWell?f_kid=1002887261) provides a TIFF log and LAS records for the same well. Match the actual curve, logging run and calibration before validation.')
