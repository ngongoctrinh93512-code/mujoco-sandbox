"""Verify matched seeds, eligibility and menu, independently recalculate revenue from each raw response."""
import json,hashlib,itertools
import numpy as np,pandas as pd
from collections import defaultdict
from source_pack import SIX,arms,A,load,OUT
def seed(s,b):return 12739000+100*SIX.index(s)+17*b
def audit(s,b,r):
    assert r['seed']==seed(s,b) and r['site']==s and r['dt']==.002
    assert r['valid_kg_schemeA']==(r['raw_kg'] if r['safe_pass'] else 0.)
    if r['safe_pass']:
        assert r['violations']==0 and r['laps']>0 and r['end_soc_pct']>=15
        assert r['min_canopy_clr_m']>=3 and r['max_swing_deg']<=30 and not r['true_phys_collision']
    value=(r['valid_kg_schemeA']*.16448169275842278-18.66-r['energy_wh']*.0007936234346310782)*3600/r['total_time_s']-40.005397789686
    assert abs(value-r['net_yuan_per_h_schemeA'])<.15
def main():
    plan=load(OUT/'lock.json')
    for f,h in plan['sha256'].items():assert hashlib.sha256(open(f,'rb').read()).hexdigest()==h
    keys=[(s,b) for s in SIX for b in range(1,6)]
    assert [tuple(z[:2]) for z in plan['order']]==keys
    assert len(set(seed(s,b) for s,b in keys))==30
    lookup={}
    for s,b in keys:
        for i,a in enumerate(arms):
            r=load(f'raw/heldout15/{s}_{b}_{a}.json')
            audit(s,b,r)
            assert r['b']==b and r['i']==a and np.allclose(np.array(r['requested'])[[0,2,3]],A[i])
            assert all(v==A[i,1] for v in r['loaded_commands'])
            lookup[s,b,a]=r
    controls=plan['actions']
    for n in [7,15]:
        for m,a in load(OUT/f'stratified_{n}.json')['actions'].items():controls['stratified'+str(n)+'/'+m]=a
    for m,a in load(OUT/'protected.json')['actions'].items():controls['protected/'+m]=a
    old=load('encoder/actors.json')
    oldorder=sorted(keys)
    for m,z in old.items():controls['actor/'+m]=[z['actions'][oldorder.index(k)] for k in keys]
    # Additional diagnostic only. These planners know the sites from earlier calibration.
    past=load('code/confirm.json')
    ki=list(map(tuple,past['keys']))
    for m,z in past['policies'].items():controls['warm/'+m]=[z[ki.index(k)] for k in keys]
    tab={m:[lookup[s,b,a] for (s,b),a in zip(keys,z)] for m,z in controls.items()}
    d=defaultdict(dict)
    for path in sorted((OUT.parent/'raw'/'heldout16').glob('*.json')):
        rs=load(path);assert len(rs)==5
        for r in rs:
            s,b,m=r['site'],r['sortie_idx'],r['policy'];audit(s,b,r)
            assert r['active_god']==(m=='god_view_oracle')
            assert not (s,b) in d[m] and set(r['speed'])<=set(c[0] for c in r['commands'])
            d[m][s,b]=r
    assert len(d)==16 and all(len(rs)==30 for rs in d.values())
    for k,rs in d.items():tab['legacy/'+k]=[rs[q] for q in keys]
    from planner import choose
    from feedback_plan import main as forecast
    fb=load('code/feedback_lock.json');assert fb==forecast()
    active=defaultdict(dict);nchange=0;altcount=0
    for config in fb:
        s,b,m=config['site'],config['b'],config['mode']
        r=load(f'raw/live_transfer/{s}_{b}_{m}.json');audit(s,b,r)
        assert (r['mode'],r['b'],r['i'])==(m,b,config['first'])
        options=config['options'];work=[r['i']]
        assert set(r['speeds'])<={z['v'] for z in options}
        for k,step in enumerate(r['history']):
            assert step['i']==work[-1]
            alt=-1
            if step['base']=='continue':
                x,v=choose(options,r['history'][:k+1],step['soc'],k+1)
                if x is not None:alt=x['i'];work.append(alt)
            assert alt==step['selected']
        assert r['work']==work
        # An unchanged plan must exactly reproduce a stationary controller when the swap rule also agrees.
        if len(set(work))==1 and all((h['selected']!=-1)==(h['base']=='continue') for h in r['history']):
            fixed=lookup[s,b,r['i']]
            assert all(fixed[k]==r[k] for k in ['net_yuan_per_h_schemeA','safe_pass','true_phys_collision','raw_kg','laps','total_time_s','energy_wh']), (s,b,m)
            altcount+=1
        if len(set(work))>1:nchange+=1
        active[m][s,b]=r
    assert len(active)==7 and nchange>0 and altcount>0
    print('Feedback episode changes',nchange,'stationary checks',altcount)
    for m,rs in active.items():tab['feedback/'+m]=[rs[q] for q in keys]
    assert all(len(rs)==30 for rs in tab.values())
    name=plan['primary']
    def vec(m,k):return np.array([r[k] for r in tab[m]])
    def net(m):return vec(m,'net_yuan_per_h_schemeA')
    def safe(m):return vec(m,'safe_pass').sum()
    x=[];y=[];z=[]
    for m,rs in tab.items():
        category=('warm calibration' if m.startswith('warm/') else 'privileged' if m=='legacy/god_view_oracle' else 'candidate' if m==name else 'comparison')
        dif=net(name)-net(m);sg=dif.reshape(6,5).mean(1)
        lo,hi=np.quantile(np.random.default_rng(70912).choice(sg,(20000,6)).mean(1),[.025,.975])
        null=np.asarray(list(itertools.product([-1,1],repeat=6)))@sg
        p=np.mean(abs(null)>=abs(sg.sum())-1.e-8)
        change=sum(i!=j for i,j in zip(controls[name],controls[m])) if m in controls else np.nan
        kg=3600*vec(m,'valid_kg_schemeA').sum()/vec(m,'total_time_s').sum()
        x.append(dict(method=m,category=category,net=net(m).mean(),safe=safe(m),collision=vec(m,'true_phys_collision').sum(),kg_h=kg,
             gap=dif.mean(),low=lo,high=hi,p=p,safe_gap=safe(name)-safe(m),different=change,won_sites=(sg>1.e-7).sum(),lost_sites=(sg< -1.e-7).sum()))
        for k,r in zip(keys,rs):
            y.append(dict(method=m,site=k[0],b=k[1],action=r.get('i',-1),seed=r['seed'],reason=r['failure_reason'],
                         net=r['net_yuan_per_h_schemeA'],safe=r['safe_pass'],collision=r['true_phys_collision'],clr=r['min_canopy_clr_m'],swing=r['max_swing_deg'],soc=r['end_soc_pct']))
        for s,g,u in zip(SIX,net(m).reshape(6,5),vec(m,'safe_pass').reshape(6,5)):
            z.append(dict(site=s,method=m,net=g.mean(),safe=u.sum()))
    df=pd.DataFrame(x).sort_values('net',ascending=False)
    df.to_csv(OUT/'leaderboard.csv',index=False)
    pd.DataFrame(y).to_csv(OUT/'records.csv',index=False);pd.DataFrame(z).to_csv(OUT/'by_site.csv',index=False)
    extra=[]
    for tag in ['feedback/5B_full','protected/5B_full','stratified15/5B_full','7/5B_full','15/5B_full']:
        for method in tab:
            diff=net(tag)-net(method);sg=diff.reshape(6,5).mean(1)
            ci=np.quantile(np.random.default_rng(70912).choice(sg,(20000,6)).mean(1),[.025,.975])
            null=np.array(list(itertools.product([-1,1],repeat=6)))@sg
            extra.append(dict(first=tag,second=method,gap=diff.mean(),low=ci[0],high=ci[1],
                safe_gap=safe(tag)-safe(method),collision_gap=int(vec(tag,'true_phys_collision').sum())-int(vec(method,'true_phys_collision').sum()),
                wins=int(sum(sg>1.e-7)),losses=int(sum(sg< -1.e-7)),p=np.mean(abs(null)>=abs(sg.sum())-1.e-8)))
    pd.DataFrame(extra).to_csv(OUT/'contrasts.csv',index=False)
    print('verified',len(lookup),len(d)*30,'on 30 independent draws')
    print(df[df.category!='warm calibration'].head(12)[['method','net','safe','collision','kg_h','gap','different']].round(3).to_string(index=False))
if __name__=='__main__':main()

