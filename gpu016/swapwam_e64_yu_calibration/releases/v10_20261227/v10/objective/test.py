from sweep import *
import pandas as pd
def pair(k,w,comp,a,b,boots):
    y=a['cost']+w*a['total']-b['cost']-w*b['total']
    pct=lambda x,z:100*(x/z-1)
    dp=pct(a['total'][boots].mean(1),b['total'][boots].mean(1))
    obj=y[boots].mean(1)
    ma,mb=summary(a),summary(b)
    return dict(task=k,w=w,comparison=comp,pct=pct(ma['total'],mb['total']),lo=np.quantile(dp,.025),hi=np.quantile(dp,.975),
                seconds=ma['seconds']-mb['seconds'],kgph=ma['rate']-mb['rate'],replenish=ma['flights']-mb['flights'],low=ma['low']-mb['low'],negative=ma['negday']-mb['negday'],
                objective=y.mean(),obj_lo=np.quantile(obj,.025),obj_hi=np.quantile(obj,.975))
def test():
    c.check()
    for f,h in json.loads((P/'fit.lock').read_text()).items():assert sha(P/f)==h
    cfg=json.loads((P/'policies.json').read_text())
    scores=[];pairs=[];store={}
    old=pd.read_csv(R/'v9/whole/ledger.csv')
    for l,j in e.read('jobs.json').items():
        for s in c.SCENES:
            k=l+'_'+s;trials={}
            boots=np.random.default_rng(836).integers(1024,size=(1500,1024))
            for w in W:
                for tag,a in cfg[k][str(w)].items():
                    x=run(l,s,j['cargo'],j['initial'],1024,7417,a if tag=='Q' else tuple(a))
                    trials[w,tag]=x
                    v=summary(x)
                    scores.append(dict(task=k,w=w,policy=tag,**v,objective=v['cost']+w*v['total']))
                    if w==0:
                        ref=old[(old.line==l)&(old.scene==s)&(old.tag==tag)].iloc[0]
                        assert all(abs(ref[f]-v[f])<1e-6 for f in v)
                    for f in ['total','seconds','low','negative','flights','kg','cost']:store[f'{k}_{w}_{tag}_{f}']=x[f]
                pairs.append(pair(k,w,'Q-linear',trials[w,'Q'],trials[w,'linear'],boots))
                if w:
                    for tag in ['Q','linear']:
                        pairs.append(pair(k,w,tag+'-own0',trials[w,tag],trials[0,tag],boots))
            print(k,'tested',flush=True)
    save('scores.csv',scores);save('paired.csv',pairs);np.savez_compressed(P/'draws.npz',**store)
    print(pd.DataFrame(pairs).query("w==5 or (w==60 and comparison=='Q-linear')").round(3).to_string(index=False))
    print('PASS 40,960 shifts. v9 baseline and common tasks confirmed.')
if __name__=='__main__':test()
