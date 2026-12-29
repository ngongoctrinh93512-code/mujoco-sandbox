"""Two decisions per mission, each prediction uses the matching closed-loop prefix. No reward in selectors."""
from pathlib import Path
import csv,os,sys,json,hashlib
from collections import Counter
import numpy as np
sys.path.insert(0,str(Path('base').resolve()))
from fit83 import check,pair,read,save
from pilot83 import predict
def choose(m,obs):
    return str(np.argmax(predict(m,obs['s'],obs['z'])))
def olddir():
    return Path(sys.argv[1]) if len(sys.argv)>1 else Path('../E84')
def ref(i,k):
    home=olddir()/'base';f=i+'_'+k+'.json'
    p=next((home/d/f for d in ('repair84','guard84','forward') if (home/d/f).exists()),None)
    if p is None:p=olddir().parent/('E83/extra' if k=='bend' else 'E83/test')/f
    a=read(p)
    assert a['case']==i and a['arm']==k
    return a
def main():
    rows=read('choices.json')
    old={r['case']:r for r in rows}
    refs=[q for h in ('14','16') for q in read('base/prior'+h+'.json')]
    logs={}
    Path('inputs').mkdir(exist_ok=True)
    for q in refs:
        i=q['case'];k=q['arm']
        f=Path('inputs')/(i+'_'+k+'.json')
        if f.exists():r=read(f)
        else:
            r=ref(i,k)
            save(f,{key:r[key] for key in ('case','spec','steps','metrics','initial_hash','records','score','arm','decisions','track','log')})
        assert q['wh']==r['metrics']['wh'] and q['seconds']==r['metrics']['seconds']
        assert check(r)==r['score']['undiscounted_return'] or abs(check(r)-r['score']['undiscounted_return'])<1e-9
        logs[i,k]=r
    m={k+'_'+v:read('weights/'+k+'_'+v+'.json') for k in ['matched','full'] for v in ['meter','still','video']}
    todo=[];choices=[];frozen={}
    for i in old:
        a=logs[i,'fast'];b=logs[i,'bend'];d=a['decisions']
        assert pair(a,b)==d[1]['step']
        assert [x['z'] for x in d]==[x['z'] for x in b['decisions']]
        row={'case':i,'host':old[i]['host'],'fast':'11','bend':'13','keep':'00','previous':old[i]['video'],'tuned':read('weights/full.json')['tuned']}
        for k,model in m.items():
            first=choose(model,d[0])
            if first=='1':row[k]=first+choose(model,d[1])
            else:row[k]=first+'?'
        # One direct multiplayer-free verification for video, even if action sequence exists.
        todo.append([i,'full_video','../weights/full_video.json','run','tested'])
        seen={'11','13','00',row['full_video']} - {s for s in row.values() if '?' in str(s)}
        for k in [*m,'tuned']:
            code=row[k]
            if k=='full_video' or code in seen:continue
            todo.append([i,k,'../weights/'+k+'.json' if k!='tuned' else code,'run','tested'])
            if '?' not in code:seen.add(code)
        choices.append(row)
    save(Path('selected.json'),choices);save(Path('todo.json'),todo)
    print('tests',len(todo),Counter(r['host'] for r in choices))
    for k in [*m,'tuned']:print(k,Counter(r[k] for r in choices))
if __name__=='__main__':main()
