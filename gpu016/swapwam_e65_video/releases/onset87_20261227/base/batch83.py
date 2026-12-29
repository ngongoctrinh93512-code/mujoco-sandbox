import sys,os,csv,subprocess,json,random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
def plan():
    ids=[r['case'] for r in csv.DictReader(open('run/jobs.csv'))]
    assert len(set(ids))==48
    train=[i for j,i in enumerate(ids) if j%3!=2]
    test=[i for i in ids if i not in train]
    rows=[]
    for k,i in enumerate(train):
        for a in range(5):
            b=(a+k)%5
            rows.append((i,'p'+str(a)+str(b),str(a)+str(b)))
    random.Random(8301).shuffle(rows)
    return train,test,rows
if __name__=='__main__':
    host,arm=sys.argv[1:];train,test,rows=plan()
    if arm=='test':
        cfg=json.load(open('rules83.json'));rows=[(i,name,pol) for i in test for name,pol in cfg.items()]
    elif arm!='learn':raise ValueError
    sub=rows[int(host=='14')::2] if arm=='learn' else [v for v in rows if test.index(v[0])%2==int(host=='14')]
    def go(t):
        path=Path(arm)/(t[0]+'_'+t[1]+'.json')
        if path.exists():
            r=json.loads(path.read_text())
            assert r['case']==t[0] and r['arm']==t[1]
            return 0
        return subprocess.call([sys.executable,'-Bu','run/drive83.py',*t,arm])
    print(host,arm,len(sub),'scheduled',flush=True)
    with ThreadPoolExecutor(max_workers=int(os.environ.get('N_WORKERS','10'))) as pool:
        ec=list(pool.map(go,sub))
    print('finished',len(ec),'errors',sum(bool(x) for x in ec),flush=True)
    assert not any(ec)
