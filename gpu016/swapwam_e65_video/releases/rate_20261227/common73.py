"""Compare all four long-route arms on one fixed denominator. Keep failures outside resource totals."""
import csv,sys,os,math
from pathlib import Path
from statistics import mean,median
from collections import Counter
os.chdir(Path(__file__).resolve().parent)
assert __debug__
arms=['guided','gentle','crest','rate']
def read(p):
    with open(p) as f:return list(csv.DictReader(f))
def write(name,rows):
    if '--write' in sys.argv:
        with open(name,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    t=read(name)
    assert len(t)==len(rows)
    for x,y in zip(t,rows):
        for k,v in y.items():
            if isinstance(v,float):assert abs(float(x[k])-v)<1.e-6
            else:assert x[k]==str(v)
def join(src):
    p=Path('control_'+src+'.csv')
    if '--write' in sys.argv:
        q=[x for x in read('../E71/'+src+'.csv') if x['arm'] in arms[:2]]
        write(p,q)
    return read(p)+read(src+'.csv')
def num(a,k):return float(a[k])
def yes(a,k):
    assert a[k] in ('True','False')
    return a[k]=='True'
def compare():
    f=join('flights');a=join('alignment')
    cohorts={m:{x['rid']:x for x in f if x['arm']==m} for m in arms}
    ids=set(cohorts['rate'])
    assert len(f)==212 and len(ids)==53 and all(set(g)==ids for g in cohorts.values())
    assert len(a)==len({(x['rid'],x['arm'],x['lap']) for x in a})
    assert all(len({g[i][k] for g in cohorts.values()})==1 for i in ids for k in ['orders','real_seconds','real_end'])
    match=sorted(i for i in ids if all(yes(g[i],'completed') for g in cohorts.values()))
    assert all(max(num(g[i],'kg') for g in cohorts.values())-min(num(g[i],'kg') for g in cohorts.values())<1e-6 for i in match)
    rows=[];hooks=[]
    for m,c in cohorts.items():
        for part,group in [('all',sorted(ids)),('outside',sorted(i for i in ids if not yes(cohorts['rate'][i],'prior'))),('common',match)]:
            b=[c[i] for i in group];ok=[x for x in b if yes(x,'completed')]
            rows.append(dict(part=part,arm=m,n=len(b),completed=len(ok),delivery=sum(int(x['delivered']) for x in b),orders=sum(int(x['orders']) for x in b),
                mae=mean(abs(num(x,'end_error')) for x in ok),bias=mean(num(x,'end_error') for x in ok),wape=100*sum(abs(num(x,'dt')) for x in ok)/sum(num(x,'real_seconds') for x in ok),
                misses=sum(yes(x,'real_low') and not yes(x,'sim_low') for x in ok),fp=sum(not yes(x,'real_low') and yes(x,'sim_low') for x in ok),
                unscored=sum(yes(x,'real_low') and not yes(x,'completed') for x in b),**{k:sum(num(x,k) for x in b) if part=='common' else '' for k in ('wh','seconds','kg')}))
        for k in range(1,1+max(int(x['orders']) for x in c.values())):
            g=[x for x in a if x['arm']==m and int(x['lap'])==k]
            planned=sum(int(x['orders'])>=k for x in c.values())
            assert all(int(c[x['rid']]['orders'])>=k for x in g)
            good=[x for x in g if yes(x,'hooked')]
            assert all(num(x,'final_xy')<.30 and num(x,'final_z')<.50 and num(x,'final_v')<.8 for x in good)
            hooks.append(dict(arm=m,lap=k,planned=planned,entered=len(g),not_entered=planned-len(g),locked=len(good),mean_time=mean(num(x,'seconds') for x in g),max_peak=max(num(x,'peak') for x in g),mean_peak=mean(num(x,'peak') for x in g),final_v=mean(num(x,'final_v') for x in good)))
    write('four.csv',rows);write('hook.csv',hooks)
    print('Matched all four',len(match),'flights,',rows[-1]['orders'],'orders')
if __name__=='__main__':compare()

