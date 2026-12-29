from pathlib import Path
import sys,json,numpy as np,hashlib
def analyze(p):
    a=json.loads(p.read_text());m=a['metrics'];i=a['case']
    f=p.with_suffix('.npz');x=np.load(f)['rows']
    assert np.isfinite(x).all() and not (p.parent.name=='legacy' and a['diff']),(p.name,a['diff'])
    out=dict(z=[d['z'] for d in a['decisions']],cmd=[d['a'] for d in a['decisions']],case=i,arm=a['arm'],failed=m['failure'],wh=m['wh'],sec=m['seconds'],kg=a['kg'],sha=hashlib.sha256(f.read_bytes()).hexdigest(),events=a['events'],changes=a['intervention'],diff=a['diff'])
    if p.parent.name in ('guard84','repair84') and (Path('legacy',p.name).exists() or Path('forward',p.name).exists()):
        ref=Path('legacy' if Path('legacy',p.name).exists() else 'forward')/p.name
        old=json.load(open(ref))
        assert old['decisions']==a['decisions']
        y=np.load(ref.with_suffix('.npz'))['rows']
        if out['changes']:
            t=out['changes'][0][0]
            assert np.array_equal(x[x[:,0]<=t],y[y[:,0]<=t])
            assert all(z==w for z,w in zip(old['log'],a['log']) if z[0]*.25<t-1e-6)
        else:assert not a['diff'] and np.array_equal(x,y)
    if not m['finished']:
        assert not a['receipts']
        return out
    assert [q[1] for q in a['records']]==['launch','hook','release','receipt','land']
    assert a['receipts'] and all(q[1]<=2.5 and q[2]<=.5 and q[3] and q[4] and q[5]>=100 for q in a['receipts'])
    assert all(q[1]<=1.5 and q[2]<=.25 and q[3]==2 and q[4]>=100 for q in a['landings'])
    s=x[x[:,1]>=3];t=s[:,0];assert np.max(abs(np.diff(t)-.002))<1e-6
    kg=a['kg'];support=s[:,21]/9.81/kg;load=s[:,22]/9.81
    def first(ok,d=0):
        n=round(d*500)+1
        q=np.r_[0,np.cumsum(ok,dtype=int)]
        j=np.where((q[n:]-q[:-n])==n)[0]
        return int(j[0]) if len(j) else None
    j=first(s[:,1]==4);k=first(s[:,1]==5);u=first(s[:,24]==0)
    assert abs(t[u]-a['records'][2][0])<=.0501 and abs(t[u]-t[k]-8.8)<.005
    on=(s[:,20]>0)&(s[:,24]==1)
    h=first(on)
    d=dict(arrive=0,descend=j,dwell=k,unlink=u,touch=h,half=first(on&(support>=.5),.3),full=first(on&(support>=.8),.3),slack=first((s[:,24]==1)&(load<=.5*kg),.3))
    for label,n in d.items():
        if n is None:out[label]=None;continue
        out[label]=[round(float(v),7) for v in (t[n],s[n,19],s[n,4],s[n,7],np.linalg.norm(s[n,5:7]),s[n,15],s[n,13],s[n,23],load[n],support[n],s[n,14],s[n,16],s[n,17])]
    b=s[j:k]
    out.update(timeout=int(t[k]-t[j]>=10.999),calm_timeout=int(t[j]-t[0]>=6.999),peak=float(support[on].max()) if h is not None else None,
        lowest=float(b[:,15].min()),max_load=float(load[u-150:u].max()),min_support=float(support[u-150:u].min()),settled=float(s[j-1,27]),impact=float(abs(s[h,13])) if h is not None else None,
        **{tag+suf:float(q1-q0) for tag,l,r in [('pre',None,0),('wait',0,j),('lower',j,k),('hold',k,u),('after',u,None)] for suf,col,last in [('s',0,m['seconds']),('wh',19,m['wh'])] for q0,q1 in [(0 if l is None else s[l,col],last if r is None else s[r,col])]})
    return out
if __name__=='__main__':
    name=sys.argv[1]
    r=[analyze(p) for p in sorted(Path(name).glob('*.json'))]
    Path(name+sys.argv[2]+'.json').write_text(json.dumps(r,allow_nan=False))
    print(len(r),'runs',sum(bool(v.get('timeout')) for v in r),'timer')
    for v in r:
        if v.get('timeout'):print(v['case'],v['arm'],round(v['lowest'],2),v['dwell'][5:10],v['touch'][0]-v['dwell'][0])
