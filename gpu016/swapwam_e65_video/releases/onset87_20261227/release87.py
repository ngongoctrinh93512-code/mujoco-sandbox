"""Independently measure the last continuous period below 32 kg at 500 Hz in the solver log."""
from pathlib import Path
import csv,json,sys,hashlib
import numpy as np
def test_row(p):
    a=json.loads(p.read_bytes())
    x=np.load(p.with_suffix('.npz'))['rows'];assert x.shape[1]==30
    s=x[x[:,1]>=3];d=s[s[:,1]==4];q=s[(s[:,20]>0)&(s[:,24]==1)]
    kg=a['spec']['kg'][0]
    r=dict(case=a['case'],arm=a['arm'],sha=hashlib.sha256(p.read_bytes()).hexdigest(),kg=kg,finished=a['metrics']['finished'],error=a['metrics']['failure'],valid=a['judge85']['accepted'],
      triggered=any(t[5]>0 for t in a.get('seating',[])),extra_gate=any(v[1]=='sustained_low' for v in a['judge85']['changes']),first_touch=q[0,0] if len(q) else '',impact=abs(q[0,13]) if len(q) else '',peak_support_ratio=q[:,21].max()/9.81/kg if len(q) else '',
      end_tension=d[-151:,22].mean()/9.81 if len(d) else '',entered='',released='',dwell='',low_s='',last2s_max_kg='',final_min_support='',final_peak_kg='',contact_ticks='',receipt=bool(a['receipts']),landed=bool(a['landings']))
    if not len(s):return r
    assert np.allclose(np.diff(s[:,0]),.002,atol=1e-7,rtol=0)
    w=s[s[:,1]==5]
    if len(w):r['entered']=w[0,0]
    if not (s[:,24]==0).any():
        assert not r['finished'] and not r['receipt'] and not r['valid']
        return r
    i=np.flatnonzero(s[:,24]==0)[0]
    b=s[i-151:i];assert len(b)==151 and len(w)>1000
    t=s[:i,22]/9.81
    z=np.flatnonzero((t>=32)|(t<0))
    r.update(released=s[i,0],dwell=s[i,0]-w[0,0],low_s=(len(t)-(z[-1]+1 if len(z) else 0))*.002,last2s_max_kg=t[-1000:].max(),final_min_support=b[:,21].min()/9.81/kg,final_peak_kg=b[:,22].max()/9.81,contact_ticks=(b[:,20]>0).sum())
    assert r['valid']==bool(r['finished'] and r['contact_ticks']==151 and r['final_min_support']>=.5 and r['final_peak_kg']<32)
    return r
if __name__=='__main__':
    rows=[]
    for folder in sys.argv[2:]:
        for p in sorted(Path(folder).glob('*.json')):
            if folder=='control' and not p.name.endswith('_keep.json'):continue
            rows.append(test_row(p))
    with open('release'+sys.argv[1]+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(len(rows),'failed',sum(not r['finished'] for r in rows),'anomalous',[(r['case'],r['arm']) for r in rows if r['finished'] and (r['low_s']<2 or not r['valid'])])
