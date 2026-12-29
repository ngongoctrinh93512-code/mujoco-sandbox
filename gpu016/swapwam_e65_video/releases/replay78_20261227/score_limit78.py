"""Post-hoc paired verification of the bounded catch-up arm. Local scoring only."""
from score78 import get,sha,records,save,check
from statistics import mean
from pathlib import Path
import numpy as np
def maximum(k,r):
    # Independent 10 Hz proxy. Altitude violation label remains the engine decision.
    scene=Path('../E66/all96/static')/k
    m=get(scene/'scene_meta.json');z=np.load(scene/'z_grid.npy').astype(float)
    a=np.array(r['obs'])[:,1:4]+r['records'][1][5:8]
    x=a[:,0]-m['x_min'];y=a[:,1]-m['y_min']
    i=x.astype(int);j=y.astype(int);u=x-i;v=y-j
    assert (x>=0).all() and (y>=0).all() and (i+1<z.shape[1]).all() and (j+1<z.shape[0]).all()
    surface=(1-v)*((1-u)*z[j,i]+u*z[j,i+1])+v*((1-u)*z[j+1,i]+u*z[j+1,i+1])
    agl=a[:,2]-surface
    return float(agl.max()),float(np.argmax(agl)/10)
data=[];comparison=[];clear=[]
initial=records('scores.csv')
judges={z['case']:z for z in records('judge.csv')}
for c in records('cohort.csv'):
    k=c['case'];src=Path('history')/(k+'.json');assert sha(src)==c['source']
    pilot=c['group']=='pilot'
    old=get(('pilot' if pilot else 'run')+'/out/'+k+'_base.json')
    u=get('limit/out/'+k+'_bounded.json')
    row=check(u,c,judges[k],'bounded',get(src),np.array(get('donor/targets/'+k+'.json')),old)
    data.append(row)
    for label,task in [('base',old),('feedback',get(('plus' if pilot else 'extra')+'/out/'+k+'_feedback.json')),('bounded',u)]:
        h,t=maximum(k,task)
        clear.append(dict(case=k,arm=label,physical_failure=task['metrics']['failure'],approx_peak_agl=h,t=t))
for sample in ('all','cohort','excluding_two','failure'):
    ids=[c['case'] for c in data if sample=='all' or (sample=='cohort' and c['group']=='cohort') or (sample=='excluding_two' and c['group']=='cohort' and c['case']!='R4469690586') or (sample=='failure' and c['case']=='R4469690586')]
    for label in ('base','bounded'):
        rows=[r for r in initial+data if r['arm']==label and r['case'] in ids]
        joint={r['case'] for r in data if r['finished'] and r['case'] in ids}
        result=dict(group=sample,arm=label,n=len(rows),finished=sum(int(r['finished']) for r in rows),common=len(joint))
        assert len(rows)==len(ids)
        for v in ('xyz20','v20','xyz35','xyz_radius','xyz_hook','wh','loaded_wh','sec','abs_sec','abs_pp'):
            result[v]=mean(float(r[v]) for r in rows if r['case'] in joint) if joint else None
        comparison.append(result)
save('bounded.csv',data);save('bounded_summary.csv',comparison);save('ceiling.csv',clear)
for r in comparison:print(r['group'],r['arm'],r['finished'],*[round(r[v],3) if r[v] else None for v in ('xyz20','v20','wh','abs_sec','abs_pp')])
print([r for r in clear if r['case']=='R4469690586'])
