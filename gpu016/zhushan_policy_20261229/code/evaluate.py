"""Paired analysis of frozen policies with one record per deployment and sensitivity."""
from learn import *
import pandas as pd
from scipy.stats import spearmanr
R=Path('results')
def paired(x):
    x=np.array(x,float);n=len(x)
    lo,hi=np.percentile(np.random.default_rng(2912).choice(x,(50000,n)).mean(1),[2.5,97.5])
    p=np.mean(np.abs(np.array(list(itertools.product([1,-1],repeat=n)))@x)>=abs(x.sum())-1.e-9)
    jk=(x.sum()-x)/(n-1)
    return dict(mean=x.mean(),lo=lo,hi=hi,p=p,jk_min=jk.min(),jk_max=jk.max(),n=n,
                gain=int((x>1.e-9).sum()),loss=int((x<-1.e-9).sum()))
def net(r,price=164.48169275842278,swap=18.66):
    return (r['valid_kg_schemeA']*price/1000-r['energy_wh']*.7936234346310782/1000-swap)*3600/r['total_time_s']-40.005397789686
def runs(Z,steps):
    records=[]
    for s,z in Z.items():
        for name,pol in read('models').items():
            seq=play(z,pol,steps)
            for kind in ['run','with_probe','stop','probe_stop']:
                take=[z['rows'][0][0]]+seq if 'probe' in kind else seq
                for r in take:
                    records.append(dict(site=s,policy=name,account=kind,**r))
                    if 'stop' in kind and not r['safe_pass']:break
        for b in steps:
            r=max(z['rows'][b],key=lambda x:x['net_yuan_per_h_schemeA'])
            records.append(dict(site=s,policy='Hindsight',account='run',**r))
    return pd.DataFrame(records)
def rates(df):
    t=df.total_time_s
    return dict(n=len(df),passed=int(df.safe_pass.sum()),contact=int(df.true_phys_collision.sum()),
        narrow=int(df.margin_breach_3m.sum()),swing=int(df.swing_violation.sum()),low=int(df.low_soc_early_land.sum()),
        net=df.net_yuan_per_h_schemeA.mean(),pooled=np.average(df.net_yuan_per_h_schemeA,weights=t),
        kg_h=df.valid_kg_schemeA.sum()*3600/t.sum(),raw_h=df.raw_kg.sum()*3600/t.sum(),
        valid_kg=df.valid_kg_schemeA.sum(),money=(t*df.net_yuan_per_h_schemeA).sum()/3600)
def ranking(Z,steps):
    rows=[]
    for s,z in Z.items():
        for mode in ['dit5b','dit5b_single','dit5b_mask','M1_WAM_Full17f','M3_RGB1f','height','mass']:
            q=dict(height=M[:,0],mass=M[:,2]).get(mode)
            if q is None:q=z['enc'][mode]['q']
            for endpoint in ('net_yuan_per_h_schemeA','safe_pass','min_canopy_clr_m'):
                for b in steps:
                    rr=z['rows'][b];hits=[]
                    for i,j in itertools.combinations(range(7),2):
                        dy=float(rr[i][endpoint])-float(rr[j][endpoint])
                        if dy!=0:hits.append(.5+.5*np.sign(dy*(q[i]-q[j])))
                    rows.append(dict(site=s,mode=mode,b=b,endpoint=endpoint,total=len(hits),right=sum(hits)))
    return pd.DataFrame(rows)
def summary(Z,steps,tag):
    def save(df,stem):df.to_csv(R/(tag+'_'+stem+'.csv'),index=False,float_format='%.8f')
    df=runs(Z,steps)
    save(df,'episodes')
    tab=pd.DataFrame([dict(account=k,policy=p,**rates(g)) for (k,p),g in df.groupby(['account','policy'])])
    save(tab,'summary')
    solo=df[df.account=='run']
    site=pd.DataFrame([dict(site=s,policy=p,acts=''.join(map(str,g.i)),**rates(g)) for (s,p),g in solo.groupby(['site','policy'])])
    save(site,'site')
    wide=site.pivot(index='site',columns='policy',values='net')
    acts=solo.pivot(index=['site','b'],columns='policy',values='i')
    changes=[]
    for name in wide:
        delta=wide.Full-wide[name]
        changes.append(dict(ref=name,different=int((acts.Full!=acts[name]).sum()),**paired(delta)))
    d=wide.Full-wide.P0
    near=min(Z,key=lambda s: Z[s]['probe']['nearest'])
    for name,delta in [('drop-largest',d.drop(d.idxmax())),('drop-near',d.drop(near)),('by-prefix',d.groupby(d.index.str[:5]).mean())]:
        changes.append(dict(ref=name,**paired(delta)))
    for k in ['with_probe','stop','probe_stop']:
        pay=df[df.account==k].copy()
        pay['cash']=pay.total_time_s*pay.net_yuan_per_h_schemeA/3600.
        piv=pay.groupby(['site','policy']).cash.sum().unstack()
        changes.append(dict(ref=k+'_cash',**paired(piv.Full-piv.P0)))
    for price,swap in itertools.product([120,164.48169275842278,210],[10,18.66,27]):
        z=solo.copy()
        z['val']=net(z,price,swap)
        v=z.groupby(['site','policy']).val.mean().unstack()
        changes.append(dict(ref='rate_%.2f_swap_%.2f'%(price,swap),**paired(v.Full-v.P0)))
    save(pd.DataFrame(changes),'contrast')
    rk=ranking(Z,steps);save(rk,'rank')
    a=rk.groupby(['endpoint','mode','site'])[['right','total']].sum()
    a['acc']=a.right/a.total.replace(0,np.nan)
    t=a.groupby(level=[0,1])[['right','total']].sum()
    t['micro']=t.right/t.total;t['macro']=a.acc.groupby(level=[0,1]).mean()
    save(t.reset_index(),'ranksum')
    print(tag,'nearest',near,Z[near]['probe']['nearest'],'primary',paired(d))
    print(tab[tab.account=='run'][['policy','passed','contact','net','pooled','kg_h']].round(2).to_string(index=False))
    print(acts[['P0','Rule','Full','Sensors','BC','Free']].groupby(level=0).agg(lambda x:''.join(map(str,x))).assign(delta=d.round(2)))
def main():
    import hashlib
    for line in Path('code/LOCK').read_text().splitlines():
        h,p=line.split('  ')
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
    Z=read('test')['sites']
    assert len(Z)==11 and not set(D)&set(Z)
    summary(Z,(1,2,3),'main')
    if (R/'test6.json').exists():
        for name in ('test','dev'):
            long=read(name+'6'); short=read(name)
            for s,z in long['sites'].items():
                assert z['rows'][:4]==short['sites'][s]['rows']
                assert z['enc']==short['sites'][s]['enc']
                assert z['probe']==short['sites'][s]['probe']
        summary(read('test6')['sites'],(4,5),'stress')
    full=(R/'dev6.json').exists()
    allz={**read('dev6' if full else 'dev')['sites'],**read('test6' if full else 'test')['sites']}
    allrows=[dict(site=s,**r) for s,z in allz.items() for b in z['rows'] for r in b]
    assert len(set((r['seed'],r['i']) for r in allrows))==len(allrows)
    assert max(abs(net(r)-r['net_yuan_per_h_schemeA']) for r in allrows)<.25
    assert not any(r['safe_pass'] and (r['failure_reason'] or r['true_phys_collision']) for r in allrows)
    a=pd.DataFrame([dict(site=s,split='dev' if s in D else 'test',**z['probe']) for s,z in allz.items()])
    a.to_csv(R/'sites.csv',index=False)
    print('verified',len(allrows),'offset median abs and max',a.offset.abs().median(),a.offset.abs().max())
if __name__=='__main__':main()
