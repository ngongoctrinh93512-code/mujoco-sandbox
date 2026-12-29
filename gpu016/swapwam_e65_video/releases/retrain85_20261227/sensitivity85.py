"""At the last decision, fitted action values are linear in logged returns for fixed features/actions/penalty."""
from pathlib import Path
import csv,json,numpy as np,sys,copy
sys.path.insert(0,str(Path('base').resolve()))
from fit83 import read,fit
from pilot83 import predict
def dump(n,rows):
    with open(n+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
paired={(q['case'],q['arm']):q for q in csv.DictReader(open('matched85.csv'))}
def small(q):
    return {k:q[k] for k in ('arm','case','decisions','score')}
full=[small(read(Path('base/train85')/(q['case']+'_'+q['arm']+'.json'))) for q in csv.DictReader(open('episodes.csv'))]
now=[r for r in full if (r['case'],r['arm']) in paired]
old=copy.deepcopy(now)
for r in old:r['score']['undiscounted_return']-=float(paired[r['case'],r['arm']]['delta_reward'])
later=read('choices.json')
probes=[read('inputs/'+q['case']+'_fast.json')['decisions'] for q in later]
def pred(model):
    return np.array([[predict(model,j,d['z']) for j,d in enumerate(pair)] for pair in probes])
def stats(x):
    a=x[:,0,:].argmax(1);b=x[:,1,:].argmax(1)
    return dict(first1=int(sum(a==1)),**{'action'+str(j):int(sum(b==j)) for j in range(5)},mean_margin=float(np.mean(x[:,1,0]-x[:,1,3])))
original=pred(fit(old,'video'));new=pred(fit(now,'video'))
assert ''.join(str(z) for z in original[:,1,:].argmax(1))==''.join(z['video'][1] for z in later)
assert np.allclose(new,pred(read('weights/matched_video.json')),rtol=0,atol=1e-12)
print('old',stats(original),'new',stats(new))
deltas=[]
for j,r in enumerate(now):
    a=paired[r['case'],r['arm']]
    if a['change']=='':continue
    take=old.copy();take[j]=r
    x=pred(fit(take,'video'))
    change=x[:,1]-original[:,1];deltas.append(change)
    if len(deltas)==1:rows=[]
    revert=now.copy();revert[j]=old[j]
    rev=stats(pred(fit(revert,'video')))
    rows.append(dict(case=r['case'],arm=r['arm'],delta_return=a['delta_reward'],effect=np.mean(change[:,0]-change[:,3]),alone_back=stats(x)['action0'],undo_back=rev['action0'],undo_bend=rev['action3'],undo_first=rev['first1']))
assert np.max(abs(np.sum(deltas,axis=0)-(new[:,1]-original[:,1])))<1.e-10
dump('influence',rows)
leave=[]
for name,data in [('old',old),('matched',now),('full',full)]:
    for i in sorted(set(q['case'] for q in data)):
        res=stats(pred(fit([q for q in data if q['case']!=i],'video')))
        leave.append(dict(regime=name,removed=i,**res))
    print(name,'range 1st; back@1; bend@1',[(min(v),max(v))for v in [[q[k]for q in leave if q['regime']==name]for k in ('first1','action0','action3')]])
dump('leave_one',leave)
directions=[]
for k,g in zip(('old','matched','full'),(old,now,full)):
    model=fit(g,'video')
    for mode in ('all','no_motion','no_image'):
        vals=pred(model)
        if mode!='all':
            for row,ds in enumerate(probes):
                for j,d in enumerate(ds):
                    z=np.array(d['z']);z[18:22 if mode=='no_motion' else 23]=0
                    if mode=='no_image':z[14:]=0
                    vals[row,j]=predict(model,j,z)
        directions.append(dict(model=k,feature=mode,**stats(vals)))
dump('features',directions)
