"""Secondary analysis: pre-day-only thresholds. Same candidate grid as independent simple feature rules."""
from rebound92 import *
def select(pred,actual):
    grid=sorted(set(pred.tolist()),reverse=True)
    return next(h for h in grid if np.sum((pred>=h)*actual)>=.8*np.sum(actual))
def training_predictions(x,y,ids):
    out=np.empty(len(x))
    for i in np.unique(ids):
        keep=ids!=i
        out[~keep]=fit(x[keep],y[keep],x[~keep])
    return out
results=[];flags=[]
for dev,test in [('07','08'),('22','25')]:
    u=days==dev;v=days==test
    train_ids=np.array([r['case'] for r in a])[u]
    for method in ('tail','motion','either','load','both'):
        if method in ('tail','motion','either'):
            if method=='tail':scores=x[:,1]/10
            elif method=='motion':scores=x[:,12:].max(1)/.5
            else:scores=np.maximum(x[:,1]/10,x[:,12:].max(1)/.5)
            p,q=scores[u],scores[v]
        else:
            z=x[:,:6] if method=='load' else x
            p=training_predictions(z[u],y[u],train_ids)
            q=fit(z[u],y[u],z[v])
        h=select(p,y[u])
        alarm=q>=h
        yy=y[v]
        out=dict(day=test,method=method,threshold=h,train_recall=np.mean(p[y[u]==1]>=h),n=len(q),tp=yy[alarm].sum(),fp=(1-yy[alarm]).sum(),fn=yy[~alarm].sum(),tn=(1-yy[~alarm]).sum(),recall=np.mean(alarm[yy==1]),precision=yy[alarm].mean() if alarm.any() else None)
        results.append(out)
        print(test,method,*[round(float(out[k]),3)for k in ('threshold','train_recall','tp','fp','fn','tn','recall','precision')])
        for j,i in enumerate(np.flatnonzero(v)):
            flags.append(dict(case=a[i]['case'],leg=a[i]['leg'],day=test,method=method,score=q[j],threshold=h,flag=int(alarm[j]),target=y[i]))
save('tuned92.csv',results);save('flags92.csv',flags)
