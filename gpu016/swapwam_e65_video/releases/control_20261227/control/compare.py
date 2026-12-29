from pathlib import Path
import pandas as pd,numpy as np,json,os
os.chdir(Path(__file__).resolve().parent)
exec(Path('interval.py').read_text())
w=pd.read_csv('wait.csv').merge(pd.read_csv('thresholds.csv'),on='rid',validate='1:1')
p=pd.read_csv('paired.csv').set_index(['rid','leg'])
g=pd.read_csv('grid.csv').set_index(['rid','leg']).sort_index()
prev=pd.read_csv('prior_check.csv').set_index('rid')
def interp(data,d,leg,fractions):
    x=data.x.to_numpy()/d
    if leg=='loaded':x=1.-x
    ts=data.t_s.to_numpy()
    out=[]
    for y in fractions:
        i=np.flatnonzero((x[:-1]<y)&(x[1:]>=y))[0]
        out.append(ts[i]+(ts[i+1]-ts[i])*(y-x[i])/(x[i+1]-x[i]))
    assert (np.diff(out)>0).all()
    return np.asarray(out)
def read(tag,rid):
    folder=Path(tag)/rid
    return pd.read_csv(folder/'sim.csv'),json.loads((folder/'summary.json').read_text())
rows=[]
for r in w.itertuples():
    rid=r.rid
    b,c=read('prior',rid)
    if (Path('full')/rid).exists():
        x,_=read('full',rid)
        pd.testing.assert_frame_equal(b,x[b.columns],check_exact=True)
    for v in ['prior','local','local_missing']:
        a,k=read(v,rid)
        assert k['success'] and not k['failure'] and not k.get('violations',0) and k['dt']==.002
        for field in ['d_m','dh_m','loaded_speed','params','ap','payload_kg','caps','height_profile','loaded_z','loaded_xy','light_xy','soc_start','seed']:
            assert c[field]==k[field]
        assert a.energy_wh.is_monotonic_increasing and a.soc_pct.is_monotonic_decreasing
        assert a.iloc[-1].phase=='SWAP_BATTERY'
        i,j=load_interval(a.cable_tension_N.to_numpy()/9.81,r.level_hi,r.level_lo)
        for leg,f in [('loaded',a.iloc[i:j+1]),('light',a.iloc[:i])]:
            o=p.loc[(rid,leg)]
            xyz=g.loc[(rid,leg)].sort_values('progress')
            assert len(xyz)==81
            tt=interp(f,k['d_m'],leg,xyz.progress)
            field=lambda key:np.interp(tt,f.t_s,f[key])
            dx=field('y')-xyz.y.to_numpy()
            dz=field('rel_h_m')-xyz.rel_h_m.to_numpy()
            rec=dict(rid=rid,route=r.line,leg=leg,version=v,abs_v=np.mean(abs(field('vxy')-xyz.vxy.to_numpy())),abs_z=np.mean(abs(dz)),err3d=np.mean(np.hypot(dx,dz)),travel_err=abs(tt[-1]-tt[0]-o.travel_s),mid_pp_err=abs(field('soc_pct')[0]-field('soc_pct')[-1]-o.window_soc_pp),duration=f.t_s.iloc[-1]-f.t_s.iloc[0],dt_err=abs(f.t_s.iloc[-1]-f.t_s.iloc[0]-o.aligned_duration_s),pp_err=abs(f.soc_pct.iloc[0]-f.soc_pct.iloc[-1]-o.soc_pp),all_wh=a.energy_wh.iloc[-1],all_s=a.t_s.iloc[-1],peak_N=a.cable_tension_N.max())
            if leg=='loaded' and v=='prior':
                for col in prev.columns:assert abs(prev.loc[rid,col]-rec[col])<.0001,(col,rec[col],prev.loc[rid,col])
            if leg=='light':rec['duration']=np.nan
            rows.append(rec)
df=pd.DataFrame(rows)
df.to_csv('scores_final.csv',index=False)
stats=df.groupby(['route','leg','version']).mean(numeric_only=True)
stats.to_csv('means_final.csv')
print(stats.round(3).to_string())
assert len(df)==96
for line,d in df.query("leg=='loaded'").groupby('route'):
    b=d[d.version=='prior'].set_index('rid')
    a=d[d.version=='local_missing'].set_index('rid')
    print(line,'change Wh %',round(100*(a.all_wh.sum()/b.all_wh.sum()-1),3),'lower Wh n',int((a.all_wh<b.all_wh).sum()))
print('Verified fixed settings, archived original and 16 paired physics replays')
