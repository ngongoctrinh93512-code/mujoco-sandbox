"""How much of the observed payoff change came from choosing a starting plan vs revising it?"""
from sprint import *
import pandas as pd
def main():
    table=pd.read_csv(D/'records.csv');ledger=[]
    for group,sites in [('six',SIX),('twenty',S)]:
        def one(n):return table[(table.method==n)&table.site.isin(sites)].set_index('seed').sort_index()
        p=one('learned/5B_full');s=one('static/5B_full')
        assert p.i.equals(s.i) and p.site.equals(s.site)
        a=p.net-s.net
        for rival in ('static/Mean','static/M1_WAM_Full17f_full','learned/sensors','prior/5B_full'):
            q=one(rival);assert q.index.equals(p.index)
            gain=p.net-q.net
            route=s.net-q.net
            assert np.allclose(a+route,gain)
            ledger.append(dict(sample=group,ref=rival,n=len(q),gap=gain.mean(),static_gap=route.mean(),revision=a.mean(),
                safety=int(p.safe.sum()-q.safe.sum()),up=sum(p.delta>0),down=sum(p.delta<0),avg_up=a[p.delta>0].mean(),
                avg_down=a[p.delta<0].mean(),up_contrib=a[p.delta>0].sum()/len(a),down_contrib=a[p.delta<0].sum()/len(a),
                low_base=sum(s.soc<=19),low_new=sum(p.soc<=19)))
    z=pd.DataFrame(ledger);print(z.round(3).to_string(index=False));z.to_csv(D/'gap.csv',index=False)
    six=table[table.site.isin(SIX)];first=six[six.rep==1]
    for name,x in [('six',six),('first',first),('twenty',table)]:
        a=x[x.method=='learned/5B_full'].set_index('seed')
        g=x[x.method=='prior/5B_full'].set_index('seed')
        print(name,'old gap',round((a.net-g.net).mean(),3),'failed',sum(a.safe==0),'contact',a.collision.sum())
if __name__=='__main__':main()
