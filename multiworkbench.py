"""Multi-curve workspace: shared depth calibration and independent curve extraction."""
import hashlib, io, json, re
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image, ImageDraw
from engine import trace, apply_policy

INKS=['Green','Red','Blue','Black / dark']
DISPLAY={'Green':'#16733c','Red':'#a52b35','Blue':'#2455a4','Black / dark':'#26292d'}

def sample():
    """Synthetic training raster: GR plus overlapping density and neutron."""
    im=Image.new('RGB',(810,880),(248,246,239)); d=ImageDraw.Draw(im)
    top,bottom=100,820; z=np.linspace(1500,1650,bottom-top+1)
    t=np.linspace(0,1,len(z)); wave=.5+.22*np.sin(21*t)+.10*np.sin(57*t)
    curves=[
        ('GR','GAPI',85,405,0.,150.,'Green',150*wave),
        ('RHOB','G/C3',430,775,1.95,2.95,'Red',2.57-.35*(wave-.5)+.035*np.sin(43*t)),
        ('NPHI','V/V',430,775,.45,-.15,'Blue',.10+.55*(wave-.5)+.03*np.cos(35*t))]
    d.text((85,24),'GAMMA RAY (GAPI)',fill='#222222')
    d.text((430,24),'DENSITY / NEUTRON',fill='#222222')
    for x0,x1 in [(85,405),(430,775)]:
        for x in np.linspace(x0,x1,11): d.line((x,top,x,bottom),fill='#c0c0b7')
        for j,y in enumerate(np.linspace(top,bottom,31)):
            d.line((x0,y,x1,y),fill='#a3a6a3' if j%5==0 else '#d1d1ca')
            if x0==85 and j%5==0: d.text((15,int(y)-5),str(1500+5*j),fill='#343434')
    d.text((85,76),'0',fill='#222222'); d.text((378,76),'150',fill='#222222')
    d.text((430,48),'RHOB 1.95',fill='#a52b35'); d.text((739,48),'2.95',fill='#a52b35')
    d.text((430,70),'NPHI .45',fill='#2455a4'); d.text((739,70),'-.15',fill='#2455a4')
    refs={}; configs=[]
    for mn,unit,x0,x1,a,b,ink,v in curves:
        refs[mn]=v
        xx=x0+(x1-x0)*(v-a)/(b-a)
        d.line(list(zip(xx,np.arange(top,bottom+1))),fill=DISPLAY[ink],width=3)
        configs.append({'Curve':mn,'Unit':unit,'X left':x0,'X right':x1,'Left value':a,'Right value':b,'Scale':'Linear','Ink':ink})
    return im,pd.DataFrame(configs),refs

def extract_tracks(image,configs,y0,y1,z0,z1,threshold=.35):
    """All tracks use one depth interval; native samples are never silently resampled."""
    results={}
    for cfg in configs:
        mn=cfg['Curve']
        raw=trace(image,(int(cfg['X left']),y0,int(cfg['X right']),y1),z0,z1,float(cfg['Left value']),float(cfg['Right value']),cfg['Ink'],65,18,.09,cfg['Scale'])
        results[mn]=apply_policy(raw,threshold,0)
    return results

def validate_config(configs,w,h,y0,y1,z0,z1):
    if not (0<=y0<y1<h and np.isfinite([z0,z1]).all() and z0<z1): return 'Check shared depth and pixel limits.'
    if not configs or len(configs)>6: return 'Configure one to six curves.'
    seen=set()
    for c in configs:
        try:
            mn=c['Curve']; unit=c['Unit']; l,r=int(c['X left']),int(c['X right']); a,b=float(c['Left value']),float(c['Right value'])
            if not isinstance(mn,str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,15}',mn) or mn.upper() in seen: return 'Use unique curve mnemonics (letters, digits or underscore).'
            seen.add(mn.upper())
            if not isinstance(unit,str) or not unit.strip() or not(0<=l<r<w) or not np.isfinite([a,b]).all() or a==b: return f'Check {mn} track boundaries, units and scale.'
            if c['Ink'] not in INKS or c['Scale'] not in ['Linear','Logarithmic']: return f'Check {mn} ink and scale type.'
            if c['Scale']=='Logarithmic' and min(a,b)<=0: return f'{mn}: logarithmic limits must be positive.'
        except (ValueError,TypeError,KeyError,OverflowError): return 'Complete every curve property.'
    for i,c in enumerate(configs):
        for q in configs[i+1:]:
            overlap=max(int(c['X left']),int(q['X left']))<min(int(c['X right']),int(q['X right']))
            if overlap and (c['Ink']==q['Ink'] or 'Black / dark' in [c['Ink'],q['Ink']]):
                return 'Overlapping tracks require distinct coloured ink. Same-colour or dark overlapping curves are unsupported.'
    return None

@st.cache_data(show_spinner=False)
def _extract(png,config_json,y0,y1,z0,z1):
    return extract_tracks(Image.open(io.BytesIO(png)),json.loads(config_json),y0,y1,z0,z1)

def render(current_image,source_id,base=None,*,demo_mode=False,source_name='',base_confirmed=False):
    st.markdown('#### Multi-curve digitisation')
    if demo_mode:
        im,defaults,refs=sample(); y0d,y1d,z0d,z1d,du=100,820,1500.,1650.,'FT'
        source_key='multi_example_01'
        st.warning('Synthetic demonstration only — not measurements from an uploaded well.')
    else:
        im=current_image; refs={}; source_key='multi_'+source_id
        if base is None:
            st.info('Complete the unreadable calibration fields in Quick setup to use this scan.')
            st.image(im,use_container_width=True)
            return
        else:
            defaults=pd.DataFrame([{'Curve':base['mnemonic'],'Unit':base['unit'],'X left':base['roi'][0],'X right':base['roi'][2],'Left value':base['a'],'Right value':base['b'],'Scale':base['scale'],'Ink':base['color']}])
            y0d,y1d,z0d,z1d,du=base['roi'][1],base['roi'][3],base['z0'],base['z1'],base['depth_unit']
        st.text('Source: '+source_name)
        st.caption('Starts with the detected curve. Add a track only if it is visible in this scan.')
    with st.expander('Curve setup / add visible tracks',expanded=False):
        l,r=st.columns(2)
        y0,y1=l.slider('Depth pixels',0,im.height-1,(y0d,y1d),key=source_key+'y')
        unit=r.selectbox('Depth unit',['FT','M'],index=0 if du=='FT' else 1,key=source_key+'du')
        a,b=st.columns(2)
        z0=a.number_input('Top depth',value=float(z0d),key=source_key+'z0')
        z1=b.number_input('Bottom depth',value=float(z1d),key=source_key+'z1')
        edited=st.data_editor(defaults,num_rows='dynamic',hide_index=True,use_container_width=True,key=source_key+'curves',column_config={
            'Curve':st.column_config.TextColumn(required=True),'Unit':st.column_config.TextColumn(required=True),
            'X left':st.column_config.NumberColumn(min_value=0,max_value=im.width-1,step=1,required=True),
            'X right':st.column_config.NumberColumn(min_value=0,max_value=im.width-1,step=1,required=True),
            'Scale':st.column_config.SelectboxColumn(options=['Linear','Logarithmic'],required=True),
            'Ink':st.column_config.SelectboxColumn(options=INKS,required=True)})
    configs=edited.to_dict('records')
    error=validate_config(configs,im.width,im.height,y0,y1,z0,z1)
    if error: st.warning(error); return
    config_json=json.dumps(configs,sort_keys=True,allow_nan=False)
    sig=hashlib.sha256(repr((source_key,config_json,y0,y1,z0,z1,unit)).encode()).hexdigest()
    unchanged=configs==defaults.to_dict('records') and (y0,y1,z0,z1,unit)==(y0d,y1d,z0d,z1d,du)
    if not unchanged:
        verified=st.checkbox('I verified that every configured curve is present in the source and its scale is correct.',key='multi_verify_'+sig[:20])
        if st.button('Digitise configured curves',type='primary',key='multi_run',disabled=not verified):
            st.session_state['multi_approved']=sig
        if not verified or st.session_state.get('multi_approved')!=sig:
            st.image(im,caption='Verify the visible tracks before extraction.',use_container_width=True); return
    export_ok=bool(demo_mode or (base_confirmed and unchanged) or (not unchanged and st.session_state.get('multi_approved')==sig))
    if not export_ok: st.caption('Automatic preview — confirm calibration in Quick setup to export.')
    png=io.BytesIO(); im.save(png,format='PNG')
    try:
        with st.spinner('Extracting curves…'):
            results=_extract(png.getvalue(),config_json,y0,y1,z0,z1)
    except (ValueError,TypeError) as e: st.error(str(e)); return
    count=len(configs)
    fig=make_subplots(rows=1,cols=count+1,shared_yaxes=True,horizontal_spacing=.025,column_widths=[.42]+[.58/count]*count,
                      subplot_titles=['Source raster']+[c['Curve']+' · '+c['Unit'] for c in configs])
    crop=im.crop((0,y0,im.width,y1+1))
    fig.add_trace(go.Scatter(x=[0,1],y=[z0,z1],mode='markers',marker=dict(opacity=0),hoverinfo='skip',showlegend=False),row=1,col=1)
    fig.add_layout_image(dict(source=crop,xref='x',yref='y',x=0,y=z0,sizex=1,sizey=z1-z0,xanchor='left',yanchor='top',sizing='stretch',layer='below'))
    fig.update_xaxes(range=[0,1],showticklabels=False,fixedrange=True,row=1,col=1)
    rows=[]; exports=[]
    for i,c in enumerate(configs,2):
        df=results[c['Curve']]
        observed=df.Status.eq('Recovered')
        fig.add_trace(go.Scatter(x=df.Value.where(observed),y=df.Depth,mode='lines',line=dict(color=DISPLAY[c['Ink']],width=1.5),connectgaps=False,name=c['Curve']),row=1,col=i)
        lim=[float(c['Left value']),float(c['Right value'])]
        log=c['Scale']=='Logarithmic'
        fig.update_xaxes(type='log' if log else 'linear',range=list(np.log10(lim)) if log else lim,side='top',gridcolor='#cbd0d5',showline=True,mirror=True,linecolor='#7c848b',row=1,col=i)
        active=df.Status.ne('Outside visible trace')
        row={'Curve':c['Curve'],'Unit':c['Unit'],'Coverage %':round(100*observed.sum()/max(1,active.sum()),2),'Missing / review':int(df.Status.isin(['Missing','Review']).sum()),'Outside trace':int((~active).sum())}
        if demo_mode and unchanged and observed.any():
            truth=np.interp(df.Depth,np.linspace(1500,1650,len(refs[c['Curve']])),refs[c['Curve']])
            row['Synthetic MAE']=float(np.mean(np.abs(df.Value[observed]-truth[observed])))
        rows.append(row)
        exports.append(df.assign(Curve=c['Curve'],Unit=c['Unit'],Depth_unit=unit,Source_type='Synthetic demonstration' if demo_mode else 'Source raster'))
    fig.update_yaxes(range=[z1,z0],gridcolor='#d9dce0',showline=True,linecolor='#8b9197')
    fig.update_yaxes(title_text=f'Depth ({unit})',row=1,col=1)
    fig.update_layout(height=610,paper_bgcolor='white',plot_bgcolor='white',font=dict(size=10,color='#30353b'),margin=dict(l=55,r=12,t=70,b=15),showlegend=False)
    for an in fig.layout.annotations: an.update(font=dict(size=10),y=1.07)
    st.plotly_chart(fig,use_container_width=True,config={'displaylogo':False,'scrollZoom':True})
    st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
    st.download_button('Export multi-curve CSV',pd.concat(exports,ignore_index=True).to_csv(index=False),'synthetic_multicurve.csv' if demo_mode else 'multicurve.csv','text/csv',key='multi_csv',disabled=not export_ok)
    st.download_button('Export track calibration',json.dumps({'source':source_name or source_key,'source_type':'Synthetic demonstration' if demo_mode else 'Source raster','depth_unit':unit,'depth_pixels':[y0,y1],'depth_range':[z0,z1],'curves':configs},indent=2),'synthetic_calibration.json' if demo_mode else 'multicurve_calibration.json','application/json',key='multi_audit',disabled=not export_ok)
    st.caption('Native depth samples and QC status retained. No inferred values or automatic field accuracy claims.')
