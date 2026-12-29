"""Matched simulation protocol. No training records or response files are opened here."""
from pathlib import Path
import json,hashlib
import boost_policy,marginal_policy,strain_policy,sprint_runtime
OUT=Path('irl_policy')
TRIAL=OUT/'trials'
LOCK=OUT/'lock.json'
PRIMARY='irl/5B_full'
REPS=(1,2,3)
def offset(r):
    assert r in REPS
    return 27500000+10000*r
def expected(s,b,r,sites,six):
    j=six.index(s) if s in six else 10+sites.index(s)
    return 12739000+j*100+b*17+offset(r)
def digest(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def choose(p,hs):
    if p['rule']=='joint':
        return strain_policy.choose(p['launch'],p['adjust'],hs)
    if p['rule']=='marginal':return marginal_policy.choose(p,hs)
    if p['rule']=='boost':return boost_policy.choose(p,hs)
    return sprint_runtime.decide(p,hs)
def rows(extra=True):
    src=[json.loads(Path('code/'+x+'_lock.json').read_text())['rows'] for x in ['sprint','boost','marginal']]
    if extra:
        plan=json.loads(LOCK.read_text())
        assert plan['offsets']==[offset(r) for r in REPS]
        for f,h in plan['sha'].items():assert digest(f)==h,f
        src.append(plan['rows'])
    out=[]
    for a in zip(*src,strict=True):
        s,b=a[0]['site'],a[0]['b'];p={}
        for t in a:
            assert (s,b)==(t['site'],t['b'])
            assert not p.keys()&t['policies'].keys()
            p.update(t['policies'])
        for name,adj in a[2]['policies'].items():
            m=name.split('/',1)[1]
            first=p['boost/'+m]
            assert first['initial']==adj['initial']
            p['strain/'+m]=dict(initial=first['initial'],rule='joint',launch=first,adjust=adj)
        out.append((s,b,p))
    assert len(out)==72
    return out
