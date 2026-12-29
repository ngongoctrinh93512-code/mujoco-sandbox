"""Pair the wide-fov run with E79 clean, all cases. Summary printed to stderr."""
import sys,hashlib,json,csv
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
prior=root.parent
if not (prior/'judge79.json').exists():prior=Path('/data/swapwam_e65_video/releases/vision79_20261227')
get=lambda p:json.loads(p.read_text())
ref=get(prior/'judge79.json')
def read(i,folder):return get(folder/(i+'_tags.json'))
rows=[]
def num(v):return round(float(v),7)
for i in sorted(ref):
    c=read(i,prior/'clean_data');v=read(i,root/'wide_data')
    assert v['spec']==dict(c['spec'],physics='E80-wide') and v['initial_hash']==c['initial_hash']
    assert v['arm']==c['arm']=='tags' and v['sight']['B']==c['sight']['B']
    assert all(v[k]==c[k] for k in ('nav','world','start','init'))
    assert v['first_diff'] is None or v['first_diff']*.25>=v['before']-1e-5
    m=v['metrics'];b=c['metrics']
    assert not v['updates'] and not m['interventions'] and not m['swaps']
    assert bool(m['failure'])!=m['finished'] and not m['low']
    assert abs(m['delivered']-4*bool(m['failure'])-2*m['low']-.5*m['seconds']/(120+m['seconds'])-.5*m['wh']/(400+m['wh'])-v['score']['undiscounted_return'])<1e-7
    events=v['records'];B=v['sight']['B'];A=v['sight']['A']
    if B['lock'] is not None:
        assert events[1][1]=='hook' and events[:2]==c['records'][:2]
        h=v['approaches'][-1]
        assert h[6]<.30 and h[7]<.50 and h[8]<.80 and not v['contact']['1'][1] and not v['contact']['1'][4]
    else:assert m['failure']=='unconfirmed_B' and len(events)==1 and not m['delivered']
    if B['lock'] and not A['lock']:assert m['failure']=='unconfirmed_A' and len(events)==2 and not m['delivered']
    for sight in (B,A):
        if sight['lock'] is None:continue
        valid=[l for l in sight['log'] if l[4] is not None][-3:]
        assert len(valid)==3 and valid[-1][0]-valid[0][0]<=1.25
        mat=np.array([l[4] for l in valid])
        assert np.max(np.ptp(mat,axis=0))<.7 and np.allclose(np.median(mat,0),sight['lock'])
    r=dict(case=i,clean_ok=int(b['finished']),wide_ok=int(m['finished']),low=m['low'],failure=m['failure'],B_lock=int(bool(B['lock'])),A_lock=int(bool(A['lock'])),prior_A_lock=int(bool(c['sight']['A']['lock'])),B_shift=num(np.linalg.norm(np.array(v['world']['B'])[:2]-v['nav'][1][:2])),A_shift=num(np.linalg.norm(v['world']['A'][:2])),frames_A=len(A['log']))
    r.update(dict.fromkeys('A_err seconds wh d_seconds d_wh load_seconds load_pp dt dpp xyz20 v20'.split()))
    if m['finished']:
        assert A['lock'] and B['lock'] and [e[1] for e in events]==['launch','hook','release','receipt','land']
        assert len(v['receipts'])==len(v['landings'])==m['delivered']==1
        q,t=v['receipts'][0],v['landings'][0]
        assert q[1]<=2.5 and q[2]<=.5 and q[3] and q[4] and q[5]>=100
        assert t[1]<=1.5 and t[2]<=.25 and t[3]==2 and t[4]>=100
        u,w=events[1:3];dt=w[0]-u[0];pp=u[4]-w[4]
        diff=np.array(v['segment'])-ref[i]['real_20']
        r.update(A_err=num(np.linalg.norm(np.array(v['world']['A'])[:2]-A['lock'][:2])),seconds=num(m['seconds']),wh=num(m['wh']),load_seconds=num(dt),load_pp=num(pp),dt=num(dt-ref[i]['real_t']),dpp=num(pp-ref[i]['real_pp']),xyz20=num(np.linalg.norm(diff[:,:3],axis=1).mean()),v20=num(abs(diff[:,3]).mean()))
        if b['finished']:r.update(d_seconds=num(m['seconds']-b['seconds']),d_wh=num(m['wh']-b['wh']))
    rows.append(r)
assert len(rows)==48
for k in ('wide_ok','B_lock','A_lock','d_seconds','d_wh','load_seconds','load_pp','dt','dpp','xyz20','v20','A_err'):
    xs=np.array([r[k] for r in rows if r[k] is not None]);print(k,len(xs),num(xs.mean()),num(xs.sum()),num(abs(xs).mean()),file=sys.stderr)
w=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n')
w.writeheader();w.writerows(rows)
