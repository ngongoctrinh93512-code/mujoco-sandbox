"""Translate scheduled training traces to an additive, bounded motion utility."""
from irl_motion import profile
from pathlib import Path
import pandas as pd,numpy as np,json,hashlib,sys
D=Path('behavior')
def predict(row,ctx,model):
    fields=model['fields']
    value=np.array([row[k] for k in fields])
    lo,med,hi=[np.array([ctx[k+'_'+s] for k in fields]) for s in ('lo','center','hi')]
    units=np.array(model['scale'])
    # A human demonstration is not an instruction to fly arbitrarily slowly.
    # Do not extrapolate expert utility beyond the reference deciles.
    features=np.clip((value.clip(lo,hi)-med)/units,-2.5,2.5)
    score=features@np.array(model['beta'])
    # A soft two-sided empirical envelope. No preference between heights within
    # the interval. IRL cannot pay to relax the simulator's clearance test.
    diff=(value-value.clip(lo,hi))/units
    typical=np.abs(diff).clip(max=2.)
    penalty=np.dot(typical,[.8,.5,1.2,1.2,.6,.6])
    expert=6.*ctx.weight*score
    return expert,penalty,np.clip(expert-penalty,-6.,6.)
def main():
    pilot=json.loads((D/'robust.json').read_text())
    model=json.loads((D/'fit.json').read_text())
    model['beta']=[b if abs(b)>1.e-6 else 0. for b in pilot['weights']]
    c=pd.read_csv(D/'context.csv').set_index('site')
    assert c.ref_ok.min()==1 and c.index.is_unique
    a=pd.read_csv('irl_policy/actions.csv')
    j=json.load(open('code/irl_calibrate.json'))
    assert a.loc[a.ok==1,['site','i']].values.tolist()==j
    rows=[]
    for s,i in j:
        path=Path('raw/irl_cal')/f'{s}_{i}.json'
        if '--inspect' in sys.argv and not path.exists():continue
        q=json.loads(path.read_text())
        sub=a[(a.site==s)&(a.i==i)].iloc[0]
        assert q['seed']==7291000+100*sub.j and q['site']==s and q['i']==i
        assert np.allclose([q['h'],q['hm'],q['v'],q['kg']],[sub.h,sub.hm,sub.speed,sub.kg])
        t,x,y,h,l,b=np.asarray(q['track']).T
        v=np.hypot(np.gradient(x,t),np.gradient(y,t))
        z=profile(np.asarray([t,x,y,h,v,np.gradient(h,t),l,b]).T,True)
        assert z is not None and z['pairs']==1 and z['outbound']==0,(s,i,z)
        assert abs(z['dist']-sub.dist)<max(.08*sub.dist,6.)
        obs={k:z[k] for k in model['fields']}
        e,p,r=predict(obs,c.loc[s],model)
        rows.append(dict(site=s,i=i,measured_dz=z['dz'],**obs,expert=e,envelope_cost=p,irl_bonus=round(float(r),6),trace_sha=hashlib.sha256(path.read_bytes()).hexdigest()))
    motion=pd.DataFrame(rows)
    print('measured',len(motion),'motion utility',motion.irl_bonus.describe().round(3).to_dict(),flush=True)
    print(motion.groupby('site')[['expert','envelope_cost','irl_bonus']].agg(['min','max']).round(2).to_string())
    if '--inspect' in sys.argv:return
    assert len(motion)==349 and np.isfinite(motion.irl_bonus).all()
    df=a[['site','i','ok']].merge(motion[['site','i','irl_bonus']],how='left',validate='one_to_one')
    assert df.irl_bonus.isna().eq(df.ok.eq(0)).all()
    df['allowed']=1
    df.irl_bonus=df.irl_bonus.fillna(0.)
    df[['site','i','irl_bonus','allowed']].to_csv(D/'reward.csv',index=False)
    motion.to_csv(D/'motion.csv',index=False)
    files=['code/irl_'+s+'.py' for s in ['motion','match','transfer','calibrate','reward']]
    files+=['code/irl_calibrate.json','irl_policy/actions.csv']+[str(D/f) for f in ['sites.csv','fit.json','robust.json','context.csv','motion.csv','reward.csv']]
    hashes={k:hashlib.sha256(Path(k).read_bytes()).hexdigest() for k in files}
    f=D/'locked.json'
    if f.exists():assert hashes==json.loads(f.read_text())
    else:f.write_text(json.dumps(hashes,indent=2))
if __name__=='__main__':main()

