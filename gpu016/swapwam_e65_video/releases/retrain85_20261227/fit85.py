"""Train without any holdout returns or dates. Audit each five-way action prefix first."""
import sys,os,json,csv,hashlib
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
root=Path.cwd()
sys.path[:0]=[str(root/'base'),str(here/'base')]
from fit83 import fit,save,read,pair,check
from batch85 import jobs
from batch83 import plan
from pilot83 import predict
def build():
    os.chdir(root/'base')
    order=[r['case'] for r in csv.DictReader(open('run/jobs.csv'))]
    assert len(set(order))==48
    runs=[];audit=[];refs={}
    for i,arm,code in jobs():
        path=Path('train85')/(i+'_'+arm+'.json')
        q=read(path);assert q['case']==i and q['arm']==arm and i in order[:30]
        value=check(q)
        assert all(v['a']==int(code[j]) for j,v in enumerate(q['decisions']))
        pair(refs.setdefault(i,q),q)
        m=q['metrics'];a=q['judge85']
        assert not m['swaps'] and a['accepted']==m['finished'] and q['spec']['seed']==42
        if m['finished']:
            assert a['support']>=.5 and a['tension']<32.
            assert [z[1] for z in q['records']]==['launch','hook','release','receipt','land']
            assert q['receipts'] and all(z[1]<=2.5 and z[2]<=.5 and z[3] and z[4] and z[5]>=100 for z in q['receipts'])
            assert q['landings'] and all(z[1]<=1.5 and z[2]<=.25 and z[3]==2 and z[4]>=100 for z in q['landings'])
        else:assert not m['delivered']
        audit.append(dict(case=i,arm=arm,score=value,sha=hashlib.sha256(path.read_bytes()).hexdigest(),success=m['finished'],reason=m['failure'],seconds=m['seconds'],wh=m['wh'],
                      low=m['low'],changes=len(a['changes']),support=a.get('support'),impact=a.get('impact'),tension=a.get('tension')))
        runs.append(q)
    assert len(runs)==150 and len(refs)==30 and not set(order[30:])&set(refs)
    with (root/'episodes.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(audit[0]));w.writeheader();w.writerows(audit)
    old=plan()[0]
    folder=root/'weights';folder.mkdir(exist_ok=True)
    for key,data in [('matched',[r for r in runs if r['case'] in old]),('full',runs)]:
        assert len(data)==(100 if key=='matched' else 150)
        assert all(sorted(int(r['arm'][j]) for r in data if r['case']==i)==list(range(5)) for j in (1,2) for i in set(r['case'] for r in data))
        models={k:fit(data,k) for k in ('meter','still','video')}
        marginal=[[np.mean([r['score']['undiscounted_return'] for r in data if int(r['arm'][s+1])==a]) for a in range(5)] for s in (0,1)]
        tuned=''.join(str(np.argmax(v)) for v in marginal)
        for k,m in models.items():
            save(folder/(key+'_'+k+'.json'),m)
            assert m['0']['n']==m['1']['n'] and len(set(m['0']['counts']))==len(set(m['1']['counts']))==1
        meta=dict(n=len(data),train=sorted(set(r['case'] for r in data)),held=order[30:],tuned=tuned,marginal=marginal,failed=sum(not r['metrics']['finished'] for r in data),changed=sum(bool(r['judge85']['changes']) for r in data))
        save(folder/(key+'.json'),meta)
        print(key,meta['n'],'fail',meta['failed'],'changed',meta['changed'],'tuned',tuned,'counts',models['video']['1']['counts'],flush=True)
    os.chdir(root)
if __name__=='__main__':build()
