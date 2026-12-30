"""Trace groups, paired IDs, and controls. Run after observe.py and variants.py."""
from .data import load,paths,root,pd,np

def save(df,file):
 df.to_csv(root/file,index=False,float_format='%.9g',lineterminator='\n')

def analyze():
 d=load()
 on=d[d['mode']=='on'].copy()
 off=d[d['mode']=='off'].copy()
 keys=['inlet','seed','id']
 m=on.merge(off,on=keys,validate='one_to_one',suffixes=('','_off'))
 np.testing.assert_array_equal(m.t0,m.t0_off)
 s=on[on.slow].copy()
 paired=m[m.slow]
 print('Matched',len(paired),paired.speed.mean(),paired.speed_off.mean(),paired.hit_off.mean(),paired.slow_off.sum())
 for label,a in [('all',on),('slow',s),('peak',s[(s.speed>=2)&(s.speed<3)]),('other',on[~on.slow])]:
  print(label,len(a),'no rail',(~a.hit).mean(),'elevated',(a.z>.0225).mean(),'gap',a.z55.between(.0225,.03075).mean(),'never5',(a.vmax<5).mean(),'no floor',(a.n_floor==0).mean(),'above outer',a.outer_clear.mean())
 print('rho>=45 vs lower',on.groupby(on.r0>=.045).slow.agg(['size','mean','sum']))
 on['zone']=pd.cut(on.r0*1000,[0,25,35,40,45,50,52])
 save(on.groupby('zone',observed=True).agg(exits=('id','size'),slow_n=('slow','sum'),slow_fraction=('slow','mean'),mean_speed=('speed','mean'),hit_fraction=('hit','mean')).reset_index(),'release_radius.csv')
 rows=[]
 for (inlet,seed),a in on.groupby(['inlet','seed']):
  b=a[a.slow]
  q=paired[(paired.inlet==inlet)&(paired.seed==seed)]
  rows.append(dict(inlet=inlet,seed=seed,n_exit=len(a),slow=len(b),no_rail=(~b.hit).sum(),no_floor=(b.n_floor==0).sum(),never5=(b.vmax<5).sum(),always_high=(b.minz>.0225).sum(),above_at_exit=b.above.sum(),over_rail_r55=(b.z55>.0225).sum(),above_outer=b.outer_clear.sum(),last_rail_top=(b.zrail>.02).sum(),paired=len(q),on_ms=q.speed.mean(),off_ms=q.speed_off.mean(),hit_off=q.hit_off.sum(),slow_off=q.slow_off.sum()))
 save(pd.DataFrame(rows),'mechanism.csv')
 save(paired[['inlet','seed','id','speed','speed_off','hit','hit_off','z','z_off','z55','z55_off','vmax','vmax_off','minz','W_pair','W_rail','outerPairWork']],'matched.csv')
 save(s.drop(columns='mode'),'slow.csv')
 a=paths()
 example=[]
 for mode,trace in a.items():
  for particle in (6720,3136):
   o=d[(d['mode']==mode)&(d.id==particle)&(d.inlet=='urea')&(d.seed==9775)].iloc[0]
   b=trace[trace.id==particle].copy()
   b.loc[len(trace)]=o[b.columns]
   b['mode']=mode
   b['elapsed_ms']=1000*(b.t-o.t0)
   b['radius_mm']=1000*np.hypot(b.x,b.y)
   b['height_mm']=1000*b.z
   b['speed']=np.linalg.norm(b[['vx','vy','vz']],axis=1)
   example.append(b)
 save(pd.concat(example),'example.csv')
 controls=[]
 for (mode,inlet,seed),a in d.groupby(['mode','inlet','seed']):
  mid=a[(a.t0>=.06)&(a.t0<.16)]
  controls.append(dict(inlet=inlet,seed=seed,variant='baseline' if mode=='on' else 'off',flow=.55,lip_mm=32,injected=7984,exited=len(a),retained=7984-len(a),mean=a.speed.mean(),slow_pct=a.slow.mean()*100,no_rail_pct=100*(~a.hit).mean(),outer_clear_pct=100*a.outer_clear.mean(),above55_pct=100*(a.z55>.0225).mean(),middle_slow_pct=100*mid.slow.mean(),middle_n=len(mid),low_no_rail=(a.slow&(~a.hit)).sum(),slow=a.slow.sum()))
 files=[p for p in sorted(root.glob('*.jsonl')) if p.stat().st_size]
 cases=pd.concat([pd.DataFrame(controls)]+[pd.read_json(p,lines=True) for p in files],ignore_index=True)
 assert len(cases)==72 and cases.groupby('variant').size().eq(6).all()
 assert not cases.duplicated(['variant','inlet','seed']).any()
 assert (cases.exited+cases.retained==cases.injected).all()
 cases['retained_pct']=100*cases.retained/cases.injected
 cases['slow_input_pct']=100*cases.slow/cases.injected
 save(cases,'cases.csv')
 out=cases.groupby('variant').agg(n=('seed','size'),speed=('mean','mean'),slow_pct=('slow_pct','mean'),slow_min=('slow_pct','min'),slow_max=('slow_pct','max'),middle_slow_pct=('middle_slow_pct','mean'),no_rail_pct=('no_rail_pct','mean'),retained_pct=('retained_pct','mean'),above55_pct=('above55_pct','mean'),slow_input_pct=('slow_input_pct','mean'))
 print(out.round(3).to_string())
 save(out.reset_index(),'summary.csv')
 print('Work check',d.work_error.abs().max())

if __name__=='__main__':
 analyze()
