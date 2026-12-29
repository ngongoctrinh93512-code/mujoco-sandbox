"""Freeze a conservative terminal-only extension and all comparators. All variants have the same choices."""
from protected import *
from collections import defaultdict
def orders():
    init(OUT/'full.npz')
    meta=load('code/confirm.json')
    oldkeys=list(map(tuple,meta['keys']))
    kw=load(OUT/'stratified_15.json')['params']
    conditions=scenarios(t.TT)
    ans=[];queries=[]
    for m in VARS:
        r=runs(np.arange(14),conditions,m)
        z,d=policy(r,*kw)
        # Average over the five wind specifications. Limit switches when two values are within
        # the previously selected equivalence band. Prefer fast plans, then smaller load changes.
        eps=load(OUT/'protected.json')['eps']
        pool=z.reshape(6,5,-1).mean(1)
        for g,j in enumerate(t.TT):
            if t.X[j,11]<31:pool[g,A[:,0]<35]=-1.e6
            q=pool[g]
            ok=q>=q.max()-eps
            # Prefer faster legs then smaller departures from the reference 78 kg load, trading at most epsilon.
            index=max(np.where(ok)[0],key=lambda k:(A[k,1],-abs(A[k,2]-78),A[k,2],q[k]))
            for i in range(5*g,5*g+5):
                _,b,_=conditions[i]
                # Use the same held-out domain estimator and uncertainty for every comparator.
                base=d[i,index]
                alt=d[i,13]
                # Only the 31m/82kg option has a tested 4kg increment at equal speed and altitude.
                allow=bool(arms[index]==20 and alt[4]>=4.5 and alt[5]<24 and alt[6]<.15 and alt[7]<.08)
                # Onboard forecast proxy serves only as a conservative veto for models with a sling head.
                risk=None
                if m.startswith('5B'):
                    risk=t.visual[m][j,13,:,276:278].mean(0).tolist()
                    allow=bool(allow and risk[0]<.30 and risk[1]<.40)
                ans.append(dict(site=t.S[j],b=b,mode=m,initial=arms[index],allow=allow,base_drop=base[0],next_drop=alt[0],risk=risk))
    for g,s in enumerate(SIX):
        for b in range(1,6):
            k=5*g+b-1
            tests={f'local/{m}':a[oldkeys.index((s,b))] for m,a in meta['policies'].items() if not m.startswith('prev_')}
            tests['fixed/P20']=20
            for file,key in [('protected','protected'),('stratified_15','stratified')]:
                for m,a in load(OUT/(file+'.json'))['actions'].items():tests[key+'/'+m]=a[k]
            queries.append(dict(site=s,b=b,controls=tests,proposals=[o for o in ans if o['site']==s and o['b']==b]))
    return queries
if __name__=='__main__':
    q=orders()
    f=Path('code/terminal.json')
    if f.exists():assert load(f)==q
    else:f.write_text(json.dumps(q,allow_nan=False))
    for m in VARS:
        print(m,[next(o['initial'] for o in r['proposals'] if o['mode']==m) for r in q[::5]],sum(o['allow'] for r in q for o in r['proposals'] if o['mode']==m))
    print('stationary',sum(len(set(r['controls'].values())|set(o['initial'] for o in r['proposals'])) for r in q))

