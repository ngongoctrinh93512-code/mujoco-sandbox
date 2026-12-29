"""Reconstruct each decision from paired physical traces, then use the original ranking."""
from collections import Counter
from functools import lru_cache
from irl_policy import S,SIX,menu,ARMS,keys,VARS,load,pd,np,validate,HARD,export,decide_all,reward_table
from irl_policy_protocol import *
from irl_policy_runtime import choose
import sprint_score as score

used=set()
@lru_cache(None)
def fetch(s,b,r,i,k=0,d=0):
    f=TRIAL/'actions'/f'{s}_{b}_{r}_{i}_{k}_{d}.json'
    z=load(f);validate(z);used.add(f)
    assert (z['site'],z['b'],z['rep'],z['i'],z['trigger'],z['delta'])==(s,b,r,i,k,d)
    assert z['seed']==expected(s,b,r,S,SIX)
    h,v,kg=menu(s)[ARMS.index(i)]
    assert z['requested']==[h,38.71 if i==0 else h,v,kg] and set(z['speeds'])<={v}
    soc=97.
    for o in z['history']:
        assert abs(soc-o['soc']-o['drop'])<1.e-7 and o['drop']>=0
        soc=o['soc']
    seq=[i]*(1+sum(o['base']=='continue' for o in z['history']))
    if k:
        base=fetch(s,b,r,i)
        assert z['history'][:k]==base['history'][:k] and z['history'][k-1]['base']=='continue'
        if not d:
            assert z['early_swap'] and len(z['history'])==k
            seq.pop()
        else:
            assert d in (-6,-4,2,4,8) and 65<=kg+d<=90
            seq[k]=[i,d]
    else:assert not d
    assert z['work']==seq
    return z

def record(name,s,b,r,z):
    q=score.summary(name,s,b,r,z)
    q.update(early_swap=int(z.get('early_swap',False)),forced=int(z['low_soc_early_land']),
             breach=int(z['margin_breach_3m']),sway=int(z['swing_violation']),energy=z['energy_wh'])
    return q

def ledger():
    p=rows(True)
    assert [(s,b) for s,b,_ in p]==keys
    t=[]
    for s,b,pol in p:
        for r in REPS:
            for m,a in pol.items():
                i=a['initial']
                base=fetch(s,b,r,i)
                k,d=choose(a,base['history'])
                z=fetch(s,b,r,i,k,d)
                assert choose(a,z['history'])==(k,d)
                if k:
                    assert choose(a,z['history'][:k-1])==(0,0)
                    assert choose(a,z['history'][:k])==(k,d)
                t.append(record(m,s,b,r,z))
    assert used==set((TRIAL/'actions').glob('*.json'))
    for f in sorted((TRIAL/'raw/heldout16').glob('*.json')):
        chain=load(f);assert len(chain)==5
        for z in chain:
            validate(z)
            s,b,m=z['site'],z['sortie_idx'],z['policy']
            assert z['seed']==expected(s,b,1,S,SIX)
            assert z['active_god']==(m=='god_view_oracle')
            assert set(z['speed'])<=set(c[0] for c in z['commands'])
            t.append(record('legacy/'+m,s,b,1,z))
    frame=pd.DataFrame(t)
    assert Counter(frame.groupby('method').size())==Counter({216:81,90:64,30:16})
    assert not frame.duplicated(['method','seed']).any()
    print('paired records',len(t),'physical actions',len(used),flush=True)
    return frame

def shared(panel):
    m=panel.copy()
    cfg=load('code/recovery.json')
    seen=set()
    for f in sorted((TRIAL/'raw/recheck').glob('*.json')):
        z=load(f);validate(z)
        s,b,r=z['site'],z['b'],z['rep']
        assert s in HARD[1:] and z['i']==0 and z['requested']==cfg['candidates'][s][0]
        assert r in REPS and b in [1,2,3] and z['seed']==expected(s,b,r,S,SIX)
        assert z['laps']<=1 and all(o[1]=='swap_battery' for o in z['lap'])
        assert z['seed'] not in seen;seen.add(z['seed'])
        mask=m.seed.eq(z['seed']);assert mask.sum()==81
        q=record('shared',s,b,r,z);q['i']=-2
        for k,v in q.items():
            if k not in ['method','seed','site','rep','b']:m.loc[mask,k]=v
    assert len(seen)==27
    return m

def audit(frame,name):
    score.comparison(frame,PRIMARY,name)
    tab=pd.read_csv(OUT/(name+'.csv')).set_index('method').sort_index()
    x=frame.groupby('method').agg(n=('seed','size'),safe=('safe','sum'),contacts=('collision','sum'),
       cents=('net',lambda b:int((b*100).round().sum())),forced=('forced','sum'),breach=('breach','sum'),
       swap=('early_swap','sum'),swing=('sway','sum'),energy=('energy','sum'))
    assert x.n.nunique()==1 and (x.safe==tab.safe).all() and (x.contacts==tab.collision).all()
    assert np.max(np.abs(x.cents/(100*x.n)-tab.net))<1.e-8
    x.to_csv(OUT/(name+'_components.csv'))
    stats=[]
    for key in [PRIMARY,'sans_irl/5B_full','irl/sensors','irl/M1_WAM_Full17f_full']:
        a=x.loc[key];b=x.drop(key)
        win=(a.cents>b.cents)&(a.safe>=b.safe)&(a.contacts<=b.contacts)
        top=b.cents.idxmax()
        stats.append(dict(sample=name,mode=key,n=a.n,net=a.cents/(100*a.n),safe=a.safe,contact=a.contacts,
            forced=a.forced,breach=a.breach,early_swap=a.swap,rank=1+sum(b.cents>a.cents),
            wins=win.sum(),others=len(b),strict_win_all=win.all(),ties=sum(a.cents==b.cents),
            best_other=top,margin=(a.cents-b.loc[top,'cents'])/(100*a.n),unbeaten=','.join(sorted(b[~win].index))))
    return stats

def main():
    lock=load(LOCK)
    assert lock['primary']==PRIMARY
    for f,h in lock['training_sha'].items():assert digest(f)==h,f
    d,y=export()
    r=reward_table(d,OUT/'reward_used.csv')
    assert hashlib.sha256(r.to_csv(index=False).encode()).hexdigest()==lock['reward_hash']
    planned,_,_=decide_all(d,y,r,lock['scale'])
    assert planned==lock['rows'],'controller does not reproduce'
    t=ledger()
    t.to_csv(OUT/'records.csv',index=False)
    t.groupby(['method','site']).agg(n=('seed','size'),safe=('safe','sum'),contact=('collision','sum'),net=('net','mean'),forced=('forced','sum'),early_swap=('early_swap','sum')).to_csv(OUT/'sites.csv')
    size=t.groupby('method').size()
    panel=t[t.method.isin(size[size==216].index)]
    first=t[t.site.isin(SIX)&(t.rep==1)]
    six=t[t.site.isin(SIX)&~t.method.str.startswith('legacy/')]
    same=shared(panel)
    same.to_csv(OUT/'shared_records.csv',index=False)
    score.D=OUT
    trials=[]
    for name,frame in [('six',six),('first',first),('twenty',panel),('shared',same),('other14',panel[~panel.site.isin(SIX)])]:
        trials.extend(audit(frame,name))
    result=pd.DataFrame(trials)
    result.to_csv(OUT/'audit.csv',index=False)
    print(result[result['mode']==PRIMARY].drop(columns='unbeaten').round(4).to_string(index=False))
    print('PASS original paired accounting, all locked baselines, no failed flights omitted.')
if __name__=='__main__':main()
