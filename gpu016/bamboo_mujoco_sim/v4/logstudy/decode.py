from pathlib import Path
import json,sys,hashlib
import pandas as pd,numpy as np
sys.path.insert(0,'std')
from extract import parse,playrows,stdrows
L=Path('/data/zh_dji_session41');D=L/'raw'
OUT=Path('observed');OUT.mkdir(exist_ok=True)
def one(code,p,s,meta,src):
    v=p.read_bytes();u=s.read_bytes()
    j=json.loads(meta.read_text())
    if src is not None:assert src.record_id==j['serial_number'] and str(src.id)==str(j['id'])
    b=pd.DataFrame(playrows(v));z=pd.DataFrame(stdrows(u))
    n=len(b)
    if len(z)<n:raise ValueError('short')
    z=z.iloc[:n].copy()
    t=z.clock_s.round(3)
    assert t.is_monotonic_increasing and t.max()>10
    rel=np.isclose(b.p_hrel,z.h_rel_m,atol=.01)
    speed=np.isclose(b.p_vxy,z.speed_xy_ms,atol=.01)
    if rel.mean()<.99: raise ValueError('unpaired')
    soc=b.p_soc.where(b.p_soc.between(1,100))
    down=z.down_event_m.where(z.down_event_m.between(.01,500))
    socvalid=soc.notna().mean()>.98 and pd.notna(soc.iloc[0]) and pd.notna(soc.iloc[-1]) and (soc.dropna().diff().max()<=0) and soc.iloc[0]>soc.iloc[-1]
    I=z.discharge_A.where(z.discharge_A.between(0,1000))
    V=z.batt_V.where(z.batt_V.between(20,80))
    d=pd.DataFrame(dict(t_s=t,height_m=z.h_rel_m,height_ref='takeoff',speed_ms=z.speed_xy_ms,vz_ms=z.speed_up_ms,
        soc_pct=soc if socvalid else np.nan,down_channel_m=b.p_down.where(b.p_down.between(.01,500)),down_event_m=down,
        down_mode=z.down_mode,voltage_proxy_v=V,current_proxy_a=I,load_proxy_kg=z.load_proxy_kg.where(z.load_proxy_kg.between(0,250))))
    d=d[~d.t_s.duplicated(keep='last')].copy()
    dt=d.t_s.diff()
    speed1=d.speed_ms
    q=d.down_channel_m.dropna()
    # Preserve real times. No interpolation across dropouts; blank empty second bins.
    d.to_csv(OUT/(code+'.tmp'),float_format='%.4f',index=False)
    (OUT/(code+'.tmp')).replace(OUT/(code+'.csv'))
    sec=d.copy()
    ix=np.floor(sec.t_s).astype(int);sec=sec.groupby(ix).head(1)
    sec.index=np.floor(sec.t_s).astype(int)
    sec=sec.reindex(range(int(t.max())+1));sec.index.name='second'
    sec.to_csv(OUT/(code+'_1s.csv'),float_format='%.4f')
    v0=d.voltage_proxy_v*d.current_proxy_a
    return dict(code=code,model=j['drone_type'],v2_match=bool(src is not None and j['drone_type']==src.model),lap=j['delivery_work_lap'],
      kg=j['delivery_net_weight']/j['delivery_work_lap']/1000,record_s=j['end_timestamp']-j['start_timestamp'],clock_s=t.max(),
      playback_frames=n,unique_time=len(d),sec_observed=sec.t_s.count(),empty_sec=sec.t_s.isna().sum(),max_gap=dt.max(),
      height_match=rel.mean(),speed_match=speed.mean(),rel_min=z.h_rel_m.min(),rel_max=z.h_rel_m.max(),xy_p95=z.speed_xy_ms.quantile(.95),
      up_p95=z.speed_up_ms.quantile(.95),down_p05=z.speed_up_ms.quantile(.05),speed_below1_frac=(speed1<1).mean(),
      down_frames=len(q),down_p95=q.quantile(.95),down_max=q.max(),soc_valid=int(socvalid),soc_loss=soc.iloc[0]-soc.iloc[-1] if socvalid else np.nan,
      electric_frac=v0.notna().mean(),vi_Wh=(dt*v0).sum()/3600 if v0.notna().mean()>.99 else np.nan,
      sha_playback=hashlib.sha256(v).hexdigest(),sha_details=hashlib.sha256(u).hexdigest())
if __name__=='__main__':
    x=pd.read_csv('sample.csv').set_index('code')
    rows=[]
    for code in ['ref']+list((L/'order').read_text().splitlines()):
        if code=='ref':p,s=L/'sample.bin',L/'sample_std_detail_url.bin'
        else:p,s=D/(code+'.bin'),D/(code+'.std')
        if not s.exists():continue
        try:
            r=one(code,p,s,D/(code+'.json'),x.loc[code] if code!='ref' else None);rows.append(r)
            print(code,r['model'],r['clock_s'],r['lap'],r['soc_valid'],r['empty_sec'],round(r['height_match'],3),round(r['speed_match'],3),flush=True)
        except Exception as ex:print('error',code,type(ex).__name__,str(ex) if str(ex) in ['short','unpaired'] else '',flush=True)
    pd.DataFrame(rows).to_csv('quality.csv',index=False,float_format='%.6f')
