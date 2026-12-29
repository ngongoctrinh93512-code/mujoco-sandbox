"""Read completed jobs, do not launch a simulation. Return aggregates, no identifiers."""
from pathlib import Path
import json,numpy as np,csv,sys,hashlib,gzip
host=sys.argv[1]; arm='audit'; rr=[]
def read(p):return json.loads(p.read_bytes())
def load(p):return np.load(p.with_suffix('.npz'))['rows']
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
def base(a):return {k:v for k,v in a.items() if k not in ('arm','detail112','control112')}
for p in sorted(Path('runs112_audit').glob('*json')):
    orig=Path('runs111')/p.name.replace('_audit','_wait')
    a=read(p);old=read(orig);x=load(p)
    assert base(a)==base(old) and np.array_equal(x,load(orig))
    rr.append(dict(case=a['case'],sha=digest(x),ok=int(a['metrics']['finished']),status=a['metrics']['failure'] or 'ok',ticks=len(x)))
assert len(rr)==24
t,=Path('runs112_track').glob('*json')
a=read(t);y=load(t);orig=Path('runs111')/t.name.replace('_track','_wait')
o=read(orig);x=load(orig)
j=np.flatnonzero(x[:,1]==2)[0]
assert np.array_equal(y[:j+1],x[:j+1]) and o['spec']==a['spec'] and o['initial_hash']==a['initial_hash']
ts,w0,w1,l=a['control112']
assert abs(ts-x[j,0])<.0021 and np.allclose(w1,.25*np.array(w0)+[.75,0,0])
def record(b,z):
    m=b['metrics'];return dict(ok=m['finished'],status=m['failure'] or 'ok',observed_s=m['seconds'],observed_Wh=m['wh'],max_sample_angle=float(z[:,23].max()),ticks=len(z))
data=dict(same=rr,pilot=dict(case=a['case'],old=record(o,x),new=record(a,y),original=w0,trial=w1,delays=l,common_ticks=int(j+1)))
Path('result112_'+host+'.json').write_text(json.dumps(data,allow_nan=False))
