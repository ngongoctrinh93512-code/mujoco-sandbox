"""Validate paired low-load windows and contact evidence."""
import csv,json,os,numpy as np
from pathlib import Path
from collections import defaultdict
def tab(p):
    with open(p) as f:return list(csv.DictReader(f))
def read(p):return json.loads(p.read_bytes())
def save(f,rows):
    with open(f,'w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def parse(rows):
    d=defaultdict(list)
    for r in rows:
        a=d[r['case']]
        assert int(r['tick'])==len(a)-80
        a.append([float(r[k]) if r[k] else np.nan for k in ['s','z','v','vz','kg']])
    for a in d.values():
        assert np.shape(a)==(81,5) and np.isfinite(np.array(a)[:,:4]).all()
    return {i:np.array(a) for i,a in d.items()}
truth=parse(tab('landing111.csv'))
old=tab('touch111.csv')
assert len(old)==len({(r['case'],r['n']) for r in old})==281
r0={r['case']:r for r in old if r['n']=='110'}
cases=tab('cases111.csv');ids=[r['case'] for r in cases if r['arm']=='wait' and int(r['ok'])]
late={r['case'] for r in cases if r['group']=='late'}
checks={r['case']:r for r in tab('checks111.csv')}
m={};record={};geom={};rr=[]
for n in [103,110,111]:
    p=Path('base') if n==111 else Path(os.environ.get('E'+str(n),'../E'+str(n)))/'base'
    m[n]=parse(sum([tab('base/end%d_%d.csv'%(n,h)) for h in (14,16)],[]))
    for h in (14,16):
        for row in read(p/f'audit{n}{h}.json'):
            if row['success']:record[n,row['case']]=row
    assert set(m[n])=={i for j,i in record if j==n}
for h in [14,16]:
    for r in read(Path('base/geom111_%d.json'%h)):
        i=r['case'];assert int(r0[i]['stage'])==3 and abs(float(r0[i]['vz'])-r['vertical_speed'])<1e-6
        geom[i]=r
assert set(geom)=={i for i in r0 if int(r0[i]['stage'])==3}
for i in ids:
    a=record[110,i];b=record[111,i];g=geom.get(i,{})
    assert b['first_stage']==int(checks[i]['stage'])
    assert abs(a['impact']-float(r0[i]['impact']))<1e-6
    row=dict(case=i,late=int(i in late),old_stage=r0[i]['stage'],new_stage=b['first_stage'],old_mps=a['impact'],new_mps=b['impact'],old_peak=a['peak'],new_peak=b['peak'],old_s=float(r0[i]['before_descent']),new_s=b['wait_time']-b['at_contact'],pre_ticks=b['before_ticks'],horiz_gap=g.get('position_gap'),collision_geom=g.get('name'),axis=g.get('axis'),tilt=g.get('tilt_deg'),cargo_agl=g.get('cargo_center_above'),contact_dz=g.get('offset',[0,0,None])[2],terrain_change=g['point_ground']-g['local_ground'] if g else None,plane_r=np.linalg.norm(g['contact_offset'][:2]) if g else None)
    rr.append(row)
save('contacts111.csv',rr)
summary=[]
for kind,g in [('all',ids),('early',[i for i in ids if i not in late]),('late',[i for i in ids if i in late]),('before_descent',[i for i in ids if i in geom])]:
    for title,seg in [('last8',slice(None)),('last3',slice(50,None))]:
        for j,k in enumerate(['s','z','v','vz','kg']):
            ds={n:np.array([np.nanmean(abs(m[n][i][seg,j]-truth[i][seg,j])) for i in g]) for n in m}
            assert np.isfinite(list(ds.values())).all()
            u=ds[111]-ds[110]
            summary.append(dict(group=kind,period=title,key=k,n=len(g),hold=ds[103].mean(),pace=ds[110].mean(),wait=ds[111].mean(),delta=u.mean(),less=int(sum(u< -1e-6)),more=int(sum(u>1e-6))))
            if kind=='all':print(title,k,*[round(ds[n].mean(),3) for n in ds])
save('arrival111.csv',summary)
for c in ['old_stage','new_stage']:print(c,[sum(int(r[c])==g for r in rr) for g in (3,4,5)])
for r in rr:
    if r['collision_geom']:print(r['case'],r['collision_geom'],*[round(r[k],3) for k in ('axis','tilt','contact_dz','terrain_change','plane_r','old_mps','new_mps','old_peak','new_peak')])
for host in (14,16):
    def load(path):
        d=defaultdict(list)
        for r in tab(path):
            del r['arm'];d[r['case']].append(r)
        return d
    x=load(Path(os.environ.get('E110','../E110'))/('base/trace110_%d.csv'%host));y=load('base/trace111_%d.csv'%host)
    for i in y:assert x[i]==y[i]
print('identical 12 s',len(ids))
