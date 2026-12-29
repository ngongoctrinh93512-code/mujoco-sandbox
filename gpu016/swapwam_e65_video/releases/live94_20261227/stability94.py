"""Offline sensitivity, fitted once on clean early flights, no test-label adaptation."""
from score94 import *
jobs=list(csv.DictReader(open(Path(os.environ.get('E85','../E85'))/'base/run/jobs.csv')))
ids=[j['case'] for j in jobs]
def stack(field):return np.concatenate([np.load('base/features94'+h+'.npz')[field] for h in ['14','16']])
c=stack('case');m=stack('meter');p=stack('pix');e=stack('event')
Y=np.concatenate([np.load('base/labels94'+h+'.npz')['swing'] for h in ['14','16']])
keys=np.concatenate([np.flatnonzero(c==i)[8:-4] for i in ids])
train=np.isin(c[keys],ids[:30]);idx=keys[~train]
targets=np.array([[max(Y[k+1:k+5]),Y[k]] for k in keys])
weights=dict(np.load('predict94.npz'))
def model(name):return [weights[name+str(i)] for i in range(4)]
def design(arr,order):
    inputs=[window(m[k-8:k+1],arr[k-8:k+1]) for k in order]
    return {k:np.stack([x[k] for x in inputs]) for k in ('meter','still','video')}
rows=[]
def score(tag,method,pred):
    for subset,mask in [('all',np.ones(len(idx),bool)),('decision',e[idx]>0)]:
        vals=np.stack([np.abs(targets[~train]-pred)[mask&(c[idx]==i)].mean(0) for i in ids[30:]])
        rows.append(dict(setting=tag,method=method,subset=subset,next1=vals[:,0].mean(),current=vals[:,1].mean()))
clean=design(p,idx)
for k in clean:score('clean',k,evaluate(model(k),clean[k]))
# No coordinate shifts in the model. Bias the inferred position by one pixel without a change to the meter.
for tag,axis,d in [('x_plus',0,1),('x_minus',0,-1),('y_plus',1,1),('y_minus',1,-1)]:
    a=p.copy();a[:,axis]+=d;a[:,2]=np.hypot(a[:,0],a[:,1])
    X=design(a,idx)
    for k in ('still','video'):score(tag,k,evaluate(model(k),X[k]))
for tag,cut in [('nadir',slice(7,None)),('front',slice(0,7))]:
    a=p.copy();a[:,cut]=0
    X=design(a,keys)
    for k in ('still','video'):score(tag,k,evaluate(fit(X[k][train],targets[train]),X[k][~train]))
save('stability94.csv',rows)
print('runs',len(rows))
