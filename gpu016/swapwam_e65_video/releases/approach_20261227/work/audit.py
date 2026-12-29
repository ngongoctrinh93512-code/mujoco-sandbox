"""Check the stress mechanisms and pairwise comparisons using only exported histories."""
import csv,json,math,sys,itertools
from pathlib import Path
from faircheck import pair,verify
P=Path(__file__).resolve().parent
def save(file,rows):
    fields=list(dict.fromkeys(k for a in rows for k in a))
    if '--write' in sys.argv:
        with (P/file).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    else:
        with (P/file).open() as f:
            real=list(csv.DictReader(f))
            assert len(real)==len(rows)
            for x,y in zip(real,rows):
                for k in fields:
                    if str(y.get(k,''))!=x[k]:assert abs(float(y[k])-float(x[k]))<1.e-6
def stress():
    out=[]
    for p in sorted((P/'logged').glob('*/*.json')):
        a=json.load(p.open());m=a['metrics'];n=m['orders']
        assert n==int(p.parent.name)==m['delivered']==len(a['receipts']) and m['finished'] and a['records'][-1][1]=='land'
        assert all(x[3] and x[4] and x[5]>=100 for x in a['receipts'])
        if not int(a['lap']):continue
        b=json.load((p.parent/(a['case']+'_5_0.json')).open());r=b['metrics']
        assert b['load']==a['load'] and m['kg']==r['kg']
        z=a['log']
        assert a['mode']=='done' and [x['s'] for x in z]==['up','hold','down','slack','release','done']
        assert a['high']>=float(a['rise'])-1. and a['air']>1 and a['offset']<=2.5
        assert z[-1]['stable']>=100 and not z[-1]['loaded'] and z[-1]['speed']<=.5
        assert len(set(x['delivered'] for x in z))==1 and len(set(x['kg'] for x in z))==1
        assert all(j['t']>i['t'] and j['wh']>i['wh'] and j['soc']<i['soc'] for i,j in zip(z,z[1:]))
        assert [v[1] for v in a['records']].count('hook')==n+1
        start=int(a['lap'])
        assert a['prefix'][:start-1]==b['prefix'][:start-1]
        assert [v for v in a['records'] if v[0]<z[0]['t']]==[v for v in b['records'] if v[0]<z[0]['t']]
        out.append(dict(case=a['case'],orders=n,trigger=start,command_m=a['rise'],rise=a['high'],offset=a['offset'],peak_N=a['peak'],attempt_s=z[-1]['t']-z[0]['t'],attempt_wh=z[-1]['wh']-z[0]['wh'],attempt_pp=z[0]['soc']-z[-1]['soc'],dt=m['seconds']-r['seconds'],dwh=m['wh']-r['wh'],kg=m['kg']))
    assert len(out)==8 and all(x['dt']>0 and x['dwh']>0 for x in out)
    save('motion.csv',out)
    print('PASS 12 replays, 8 local lifts')
def matrix():
    z={};rows=[];pairs=[]
    for p in sorted((P/'matched').glob('*.json')):
        a=json.load(p.open());m=verify(a);s=a['spec'];k=s['case'],s['event_order'];arm=a['arm']
        assert arm not in z.setdefault(k,{})
        z[k][arm]=a
        rows.append(dict(case=k[0],event=k[1],arm=arm,actions=' '.join(str(row[2]) for row in a['log']),triggers=len(a['attempts']),**m))
    assert len(z)==4 and len(rows)==16
    for (rid,ev),group in z.items():
        assert set(group)=={'keep','fixed','adaptive','save'}
        for a,b in itertools.combinations(['keep','fixed','adaptive','save'],2):
            x,y=group[a],group[b]
            for u,v in zip(x['log'],y['log']):
                assert u[0:2]==v[0:2] and u[3]==v[3]
                if u[2]!=v[2]:break
            else:assert x['metrics']==y['metrics'] and x['records']==y['records']
            pairs.append(dict(case=rid,event=ev,ref=a,trial=b,**pair(x,y)))
    for key,group in z.items():
        if key[1]:continue
        for arm,a in group.items():
            b=z[(key[0],4)][arm]
            assert a['log'][:3]==b['log'][:3]
            if not b['attempts']:assert a['metrics']==b['metrics']
    save('outcomes.csv',rows);save('pairs.csv',pairs)
    print('PASS 16 missions, 24 pairs')
if __name__=='__main__':
    assert __debug__
    stress()
    if '--stress' not in sys.argv:matrix()
