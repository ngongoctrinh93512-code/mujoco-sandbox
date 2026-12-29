"""Unseen-aircraft binary transition scores and independent grid exclusion diagnostic."""
from irl import *
import json
def evaluate(test):
    folds=np.array([int(dev,16)%5 for dev in test.device.unique()])
    return test.device.map(dict(zip(test.device.unique(),folds)))
def probability(x,m,w):
    design_x,on,a,b=design(x,m)
    pa=probs(w,design_x,on)[0]
    return np.where(on>0,1-pa,pa)
def evaluate_fold(f):
    result=[]
    training=allfold!=f
    train=data.iloc[np.random.default_rng(411+f).choice(np.flatnonzero(training),150000,replace=False)]
    seen=set(data.cell[training].unique())
    test=data[~training]
    outside=~test.cell.isin(seen)
    for h in ['simple','motion','road','ridge40','ridge50']:
        w=np.array(weights[str(f)+'_'+h])
        score=probability(train,h,w)
        y=(train['on']!=train.next_on).to_numpy()
        grid=np.arange(.01,.51,.005)
        f1=[2*((score>=v)&y).sum()/((score>=v).sum()+y.sum()) for v in grid]
        threshold=grid[np.argmax(f1)]
        for name,subset in [('all',test),('newcell',test[outside])]:
            if len(subset)==0:continue
            y=(subset['on']!=subset.next_on).to_numpy()
            pred=probability(subset,h,w)
            positive=pred>=threshold
            result.append(dict(fold=f,model=h,sample=name,n=len(subset),devices=subset.device.nunique(),hits=int((positive&y).sum()),positives=int(y.sum()),calls=int(positive.sum()),threshold=threshold,sqerr=float(np.square(pred-y).sum())))
    print('fold',f,flush=True);return result
if __name__=='__main__':
    c=duckdb.connect(); c.execute('set threads=10')
    data=c.sql("select * exclude(time,map90,tick,shiftroad,shift1) from 'cache/irl.parquet' where device is not null").df()
    allfold=evaluate(data).to_numpy()
    weights=json.load(open(OUT/'irl_weights.json'))
    with ThreadPoolExecutor(3) as pool:result=sum(pool.map(evaluate_fold,range(5)),[])
    a=pd.DataFrame(result);a.to_csv(OUT/'thresholds.csv',index=False)
    b=a.groupby(['sample','model'])[['n','hits','positives','calls','sqerr']].sum()
    b['precision']=b.hits/b.calls;b['recall']=b.hits/b.positives;b['f1']=2*b.hits/(b.positives+b.calls)
    b['brier']=b.sqerr/b.n
    b.to_csv(OUT/'events.csv');print(b.to_string())
