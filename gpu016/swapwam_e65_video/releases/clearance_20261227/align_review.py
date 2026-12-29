from check_events import *
from score import score
D=Path('../E66/all96')
check(D,'inputs.sha')
cases=pd.read_csv('guided/audit.csv')
t=pd.read_csv(D/'targets.csv').merge(pd.read_csv(D/'levels.csv'),on=['rid','lap'],validate='1:1')
data=[]
def read(tag,rid):
    p=Path(tag)/'continuous'/(rid+'_archive_keep')
    return p,get(p/'result.json'),np.load(p/'trace.npz')['flight']
for tag in ('guided','align','gentle'):
    check(Path(tag),'frozen.sha')
    check(Path(tag),'inputs.sha')
    assert Path(tag,'audit.csv').read_bytes()==Path('guided/audit.csv').read_bytes()
selected=[]
for a in cases.itertuples():
    p,g,y=read('guided',a.rid)
    if g['metrics']['failure']=='alignment_timeout':selected.append((2,0,a.rid))
    elif g['metrics']['finished'] and g['orders']>=2:selected.append((1,g['approaches'][1][2],a.rid))
assert sum(v[0]==2 for v in selected)==5
for _,__,rid in sorted(selected,reverse=True)[:10]:
    a=next(x for x in cases.itertuples() if x.rid==rid)
    _,g,y=read('guided',rid)
    for tag in ('guided','align','gentle'):
        p,r,x=read(tag,rid)
        b=t[t.rid==a.rid].sort_values('lap')
        z,h=score('fixed',p,b,a)
        ix=np.flatnonzero(y[:,0]<=g['receipts'][0][0])
        assert len(ix)>1 and np.array_equal(y[ix],x[ix])
        assert np.array_equal(x,y)==(tag!='gentle')
        app=r['approaches'][1] if len(r['approaches'])>=2 else [None]*10
        k=r['light_clear']
        assert bool(any(v[2] or v[3] for v in k.values()))==(z['reason']=='return_clearance')
        z.update(arm=tag,initial_failure=bool(g['metrics']['failure']),same=np.array_equal(x,y),pre=len(ix),entry=app[2],speed=app[3],final_xy=app[6],final_z=app[7],final_v=app[8],max_ang=app[9],min_clear=min(v[0] for v in k.values()))
        data.append(z)
u=pd.DataFrame(data);u.to_csv('align_cases.csv',index=False)
print(u.groupby(['arm','initial_failure']).agg(n=('rid','size'),complete=('completed','sum'),delivered=('delivered','sum'),entry=('entry','median'),speed=('speed','median'),min_clear=('min_clear','min')).round(2))
print(u[~u.completed].groupby(['arm','reason']).size())

