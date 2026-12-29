from pathlib import Path
import json,pandas as pd
p=Path('paper')
def read(file):return pd.read_csv('results/'+file+'.csv')
def table(file,rows): (p/(file+'.tex')).write_text('\n'.join(x+r'\\' if not x.startswith('\\midrule') else x for x in rows)+'\n')
x=read('forecast_table').set_index('name');out=[]
for k,s in [('realized','5B, realized'),('estimated','5B, estimated'),('last','5B, last frame'),('zero','5B, zero vision'),('place','Position only'),('track','Position and motion'),('ego_ens','State head'),('rgb1_ens','Single-frame head'),('hist5_ens','17-frame head')]:
    if k not in x.index:continue
    if k in ['place','ego_ens']:out.append(r'\midrule')
    r=x.loc[k]
    out.append(f'{s} & {r.MAE:.3f} & {100*r.archived:.1f} & {100*r.close:.1f} & {100*r.under3:.1f}')
table('forecast_rows',out)
x=read('main_summary').query('account=="run"').set_index('policy')
out=[]
for k in ['P0','P1','P2','P3','P4','P5','P6','Score','BC','GatedBC','Rule','Sensors','Free','Full','Hindsight']:
    if k in ['Score','Hindsight']:out.append(r'\midrule')
    name=dict(Score='Max $q$',BC='Projected BC',GatedBC='Filtered BC',Sensors='No vision',Full='Learned',Free='Unfiltered',Hindsight='Hindsight').get(k,k)
    r=x.loc[k];out.append(f"{name} & {r.passed} & {r.contact} & {r.net:.2f} & {r.pooled:.2f} & {r.kg_h:.0f}")
table('main_rows',out)
if Path('results/fresh_summary.csv').exists():
    t=read('fresh_summary')
    table('fresh_rows',[f'{s.policy} & {s.passed}/{s.n} & {s.contact} & {s.net:.2f} & {s.pooled:.2f} & {s.kg_h:.0f}' for s in t[t.scope=='all'].itertuples()])
r=read('fresh_episodes')
u=r.groupby(['site','policy']).net_yuan_per_h_schemeA.mean().unstack()
v=r.groupby(['site','policy']).i.first().unstack()
table('paired_rows',[f'S{i+1:02d} & P{v.loc[key,"Robust"]} & {w.P0:.1f} & {w.P3:.1f} & {w.Robust:.1f} & {w.Robust-w.P3:+.1f}' for i,(key,w) in enumerate(u.iterrows())])
