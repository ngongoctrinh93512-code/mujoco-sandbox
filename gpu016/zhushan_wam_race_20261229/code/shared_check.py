"""Retrospective analysis only. All methods use the same recovery on the three diagnosed sites."""
from sprint_score import *
from recovery_grid import HARD,choices
def main():
    base=pd.read_csv(D/'records.csv')
    arms=base.groupby('method').size()
    x=base[base.method.isin(arms[arms==216].index)].copy()
    assert len(x)==35*216
    rows=[]
    for s,b,rep in itertools.product(HARD[1:],range(1,4),range(1,4)):
        f=Path('raw/recheck')/f'{s}_{b}_0_{rep}.json'
        r=load(f);validate(r)
        assert (r['site'],r['b'],r['rep'],r['i'])==(s,b,rep,0)
        assert list(choices(s)[0])==r['requested'] and r['seed']==expected(s,b,rep,S,SIX)
        assert r['laps']<=1 and all(v[1]=='swap_battery' for v in r['lap'])
        c=choices(s)[0];assert all(v==(c[4] if p=='CRUISE_TO_B' else c[2]) for p,v in r['speeds'])
        sel=x.seed==r['seed'];assert sel.sum()==35
        sample=summary('shared',s,b,rep,r);sample['i']=-2
        rows.append(dict(sample,initials=','.join(str(i) for i in sorted(set(x.loc[sel,'i'])))))
        for k,v in sample.items():
            if k not in ('method','site','seed','b','rep'):x.loc[sel,k]=v
    y=pd.DataFrame(rows)
    assert y.seed.nunique()==27 and not set(y.seed)&set(pd.read_csv(D/'recovery_records.csv').seed)
    y.to_csv(D/'shared_cases.csv',index=False)
    print(y.groupby('site').agg({'safe':'sum','collision':'sum','net':'mean','soc':'min','clr':'min','initials':'first'}))
    x.to_csv(D/'shared_records.csv',index=False)
    comparison(x,'learned/5B_full','shared')
    z=pd.read_csv(D/'shared.csv').set_index('method')
    for m,rows in x.groupby('method'):
        assert len(rows)==216 and rows.seed.nunique()==216
        assert abs(sum(round(a*100) for a in rows.net)/21600-z.loc[m,'net'])<1.e-9
        assert sum(rows.safe)==z.loc[m,'safe'] and sum(rows.collision)==z.loc[m,'collision']
if __name__=='__main__':main()
