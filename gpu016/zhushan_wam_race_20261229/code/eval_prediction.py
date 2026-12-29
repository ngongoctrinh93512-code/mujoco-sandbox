"""Paired test, never tune from this output. One primary = joint, separate vision ablations."""
import pandas as pd,numpy as np,json
from pathlib import Path
D=Path('reference')
A=json.load(open(D/'forecast.json'));B=json.load(open(D/'prefix.json'))
old=pd.read_csv(D/'forecast_table.csv',index_col=0)
tab=pd.read_csv(D/'route.csv')
Y=np.array(B['H']);idx=np.linspace(0,len(Y)-1,1600).round().astype(int)
H=Y[idx];F=np.array(B['flight']);d=np.array(B['day'])
assert np.array_equal(H,A['H']) and np.allclose(Y,tab.h,atol=1e-5)
i,j=np.array(A['pairs']).T
u,v=np.triu_indices(len(idx),1);gap=abs(H[u]-H[v]);mask=F[idx[u]]!=F[idx[v]]
bins={k:(u[m&mask],v[m&mask]) for k,m in [('close',(gap>0)&(gap<2)),('medium',(gap>=2)&(gap<5)),('far',gap>=5)]}
U=np.array(A['u'])
def metric(z):
    q=z[idx];e=abs(q-H);ef=abs(z-Y)
    def rank(a,b):return .5+.5*np.sign((q[a]-q[b])*(H[a]-H[b])).mean()
    ret=dict(MAE=e.mean(),mae_all=ef.mean(),archived=np.mean(((q[j]-q[i])*(U[i]-U[j])>0)+.5*(abs(q[j]-q[i])<1.e-12)),
         accuracy=rank(i,j),p90=np.quantile(e,.90),under3=(H-q>3).mean(),
         loaded=e[np.array(A['loaded'])>.5].mean(),far10=e[tab.distance.values[idx]>10].mean(),
         equalflight=pd.Series(e).groupby(F[idx]).mean().mean(),
         **{k:rank(*ab) for k,ab in bins.items()},**{'day'+str(g):e[d[idx]==g].mean() for g in range(3)})
    return ret
def main():
    pred={'track':tab.track.values,'hist5_ens':np.mean([B['hist5_'+str(a)] for a in [2601,2602,2603]],axis=0)}
    for k,z in pred.items():
        for name,x in metric(z).items():assert np.isclose(x,old.loc[k,name],atol=1.e-6),(k,name,x)
    data={};cal=[]
    for model in ['track','prefix','future','joint']:
        f=np.load('encoder/pred_'+model+'.npz')
        a=np.stack([f['s'+str(seed)] for seed in [2601,2602,2603]])
        assert a.shape==(3,7422,3) and np.isfinite(a).all()
        k='net_'+model
        for seed,t in zip([2601,2602,2603],a):data[k+'_'+str(seed)]=metric(t[:,0])
        z,unc,hi=a.mean(0).T
        pred[k]=z;data[k]=metric(z)
        cal.append(dict(model=k,coverage=np.mean(hi>=Y),low3_all=np.mean(Y-z>3),
            p90_error_all=np.quantile(abs(Y-z),.9),mae_flight=pd.Series(abs(Y-z)).groupby(F).mean().mean(),
            mae_far10=np.mean(abs(Y-z)[tab.distance.values>10]),n_far10=int((tab.distance.values>10).sum())))
    df=pd.concat((old,pd.DataFrame(data).T));df.index.name='name'
    df.to_csv('results/predict.csv')
    pd.DataFrame(cal).to_csv('results/predict_tail.csv',index=False)
    comp=[]
    for k in ('net_joint','net_future'):
        for l,z in pred.items():
            if l==k:continue
            err=abs(pred[k]-Y)-abs(z-Y)
            means=pd.Series(err).groupby(F).mean().values;assert len(means)==107
            ci=np.percentile(np.random.default_rng(2901).choice(means,(20000,len(means))).mean(1),[2.5,97.5])
            comp.append(dict(first=k,second=l,window=err.mean(),flight=means.mean(),lo=ci[0],hi=ci[1],
                         **{'day'+str(g):err[d==g].mean() for g in range(3)}))
    pd.DataFrame(comp).to_csv('results/predict_paired.csv',index=False)
    print(df.loc[list(pred),['MAE','mae_all','archived','close','far','under3','far10']].round(4))
if __name__=='__main__':main()

