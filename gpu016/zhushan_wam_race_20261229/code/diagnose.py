"""Supplementary safety diagnostics, which do not change primary policies or denominators."""
from score import *
from eval_prediction import metric,Y as H
def main():
    rows=[]
    for name in ('track','prefix','future','joint'):
        a=np.load('encoder/pred_'+name+'.npz')
        z=np.stack([a[k] for k in a.files]).mean(0)
        for k,x in [('central',z[:,0]),('upper',z[:,2])]:
            rows.append(dict(model=name,head=k,mae_all=abs(x-H).mean(),coverage=np.mean(x>=H),
                underestimate_3=np.mean(H-x>3),overestimate_3=np.mean(x-H>3),mae1600=metric(x)['MAE'],under1600=metric(x)['under3']))
    pd.DataFrame(rows).to_csv(R/'tail_diagnostics.csv',index=False)
    impossible={s for j,s in enumerate(S) if Y[j,:,:,2].max()==0}
    assert len(impossible)==4
    rows=[]
    for f,models in [('decisions',['seven/5B_full','seven/M3_RGB1f_full','seven/Mean']),('second_decisions',['5B_full','sensors','LCB','M3_RGB1f_full'])]:
        d=pd.read_csv(R/(f+'.csv'))
        for k in models:
            a=d[d.model==k]
            assert len(a)==72
            for tag,z in [('all',a),('eligible',a[~a.site.isin(impossible)]),('no_pass_in_calibration',a[a.site.isin(impossible)])]:
                rows.append(dict(table=f,model=k,group=tag,n=len(z),sites=z.site.nunique(),
                   safe=z.safe_pass.sum(),collision=z.true_phys_collision.sum(),net=z[TAGS[0]].mean()))
    pd.DataFrame(rows).to_csv(R/'coverage.csv',index=False)
if __name__=='__main__':main()

