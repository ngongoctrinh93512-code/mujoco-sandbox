from fit86 import *
from summ85 import analyse
def reports(package,mode):
    return [r for h in ('14','16') for r in read(package/'base'/(mode+h+'.json'))]
def run(direct=True):
    variants={k:read(k+'86.json') for k in kinds}
    fixed=read('fixed86.json')['fixed']
    group={n:{} for n in ['keep','10','11','12','13','14','fixed',*kinds,'ceiling']}
    choices=[];lags=Counter();states=[];scores=[];obs=[]
    screens={}
    for pack,mode in [(old,'prior'),(old,'tested'),(old,'control'),(Path('.'),'later86')]+([(Path('.'),'proof86')] if direct else []):
        for r in reports(pack,mode):
            if r['arm'] in ('keep','fast','bend','full_video','p12','p14','video86'):
                p=pack/('inputs' if mode=='prior' else 'base/'+mode)/r['path']
                if mode!='prior':assert sha(p)==r['sha']
                a=read(p)
                m=a['metrics'];check(a)
                assert r['case']==a['case'] and r['arm']==a['arm'] and m['wh']==r['wh'] and m['seconds']==r['seconds'] and r['success']==m['finished'] and m['low']==r['low']
                if 'judge85' in a:assert a['judge85']['accepted']==r['success']
                assert r['moves']==''.join(str(e['a']) for e in a['decisions'])
                assert (r['case'],r['arm']) not in screens
                screens[r['case'],r['arm']]=(a,r)
    for i in hold:
        runs=[screens[i,k] for k in ['full_video','fast','p12','bend','p14']]
        lags.update(verify(i,[r for r,q in runs]))
        k,b=screens[i,'keep'];pair(k,runs[0][0]);group['keep'][i]=b
        for j,(r,q) in enumerate(runs):
            group['1'+str(j)][i]=q
            scores.append(dict(case=i,action=j,reward=check(r),**{n:q.get(n) for n in ['wh','seconds','success','low','support','tension','impact','peak','clear_sample','max_angle']}))
        event=runs[0][0]['decisions'][1];x=event['z'];states.append(x)
        s={k:predict(m,1,x) for k,m in variants.items()}
        chosen={k:int(np.argmax(z)) for k,z in s.items()}
        for name,m in variants.items():
            assert np.argmax(predict(m,0,runs[0][0]['decisions'][0]['z']))==1
        if direct:
            q,pr=screens[i,'video86']
            r,src=runs[chosen['video']]
            assert pair(q,r) is None
            for key in ['log','track','decisions','metrics','records','spec']:assert q[key]==r[key],(i,key)
            for key in ['impact','peak','support','tension','wh','seconds','clear_sample','max_angle']:assert abs(pr[key]-src[key])<1e-8
        u=np.array([check(r) for r,q in runs])
        chosen.update(fixed=fixed,ceiling=int(np.argmax(u)))
        for method,j in chosen.items():group[method][i]=runs[j][1]
        choices.append(dict(case=i,**chosen,age=event['clock']-event['image_time'] if event['image_time']>=0 else None,frames=x[-1],gain=u.max()-u[chosen['video']],**{'score'+str(j):v for j,v in enumerate(u)},**{'est'+str(j):v for j,v in enumerate(s['video'])}))
    print('matched',lags)
    for name in ['fixed',*kinds,'ceiling']:print(name,Counter(o[name] for o in choices))
    csvout('actions86',choices);csvout('trials86',scores)
    analyse('test86',group,[('video',n) for n in ['keep','fixed','10','12','13','14','meter','still']]+[('ceiling',n) for n in ['video','keep','10','12']])
    data=training()
    influence=[];rank=[]
    for k in kinds:
        for i in train:
            m=fit({j:r for j,r in data.items() if j!=i},k)
            row=[int(np.argmax(predict(m,1,z))) for z in states]
            influence.append(dict(model=k,omit=i,**dict(zip(hold,row))))
            z,u=data[i]
            if z is not None:
                a=int(np.argmax(predict(m,1,z)))
                ue=np.array([r[1] for j,r in data.items() if j!=i])
                c=int(np.argmax(ue.mean(0)))
                rank.append(dict(model=k,case=i,pick=a,fixed=c,best=int(np.argmax(u)),diff=u[a]-u[c],miss=u.max()-u[a]))
        a=[q for q in rank if q['model']==k]
        print(k,'loo training',Counter(q['pick'] for q in a),'vs rule',np.mean([q['diff'] for q in a]),'later',Counter(sum(o[i]==1 for i in hold) for o in influence if o['model']==k))
    csvout('delete86',influence);csvout('holdone86',rank)
if __name__=='__main__':run('--pre' not in sys.argv)

