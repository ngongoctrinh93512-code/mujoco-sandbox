"""Repeat frozen decisions with all released mass. No re-ranking, retiming or refitting."""
import control
from control import *
def raw_kernel(key):
    f,d,h,r,p=key
    q=d*SPEED*p/M2_MU
    i=CFG['materials'].index(f)
    j=CFG['rpm'].index(r)
    w=[];a=[]
    for v,weight in pairs(q,np.array(CFG['Q'])):
        path=ROOT/'dem/results'/f'{i}_{v}_{j}_full.csv'
        s=pd.read_csv(path).values
        a.append(s[:,3:10]);w.append(weight*s[:,10]/s[:,10].sum())
    pts=propagate(np.vstack(a),h,SPEED,CFG['density_kg_m3'][i])
    n=int(np.ceil(np.abs(pts[:,:2]).max()/DX))+1
    if n>=PAD-3:raise ValueError('Extend domain')
    e=DX*(np.arange(-n,n+2)-.5)
    k=np.histogram2d(pts[:,1],pts[:,0],[e,e],weights=np.hstack(w))[0]
    assert abs(k.sum()-1)<1e-8
    return key,k
def judge(row):
    f,d,h,r,p=[row[name] for name in keys]
    key=(f,d,h,r,p)
    z=simulate(row['scene'],key,row['action'],row['along'],row['margin_m'],lag)
    assert abs(z['kg']-row['kg'])<1e-7
    out={k:row[k] for k in ['scene','train','policy','action','kg']+keys}
    for k in ['waste_pct','over150_pct','under50_pct','mean_ratio','mass_error_kg','safe']:
        out[k+'_bank']=row[k];out[k+'_full']=z[k]
    return out
if __name__=='__main__':
    keys=['fertilizer','kg_mu','height','rpm','pitch_m']
    data=pd.read_csv(HERE/'results.csv').query("policy!='base'")
    lag=getlag()
    npk=data.drop_duplicates(keys)
    desc={tuple(row[k] for k in keys):row for row in npk.to_dict('records')}
    with ProcessPoolExecutor(N_WORKERS,mp_context=get_context('fork')) as ex:
        control.KERNELS={}
        for key,k in ex.map(raw_kernel,desc):
            control.KERNELS[key]=(desc[key],k)
            print(key,flush=True)
    with ProcessPoolExecutor(N_WORKERS,mp_context=get_context('fork')) as ex:
        frame=pd.DataFrame(ex.map(judge,data.to_dict('records')))
    frame.to_csv(HERE/'full_policy.csv',index=False)
    print(frame.groupby('policy')[['safe_full','over150_pct_full','mass_error_kg_full']].agg(['min','max','sum']).to_string())
    print(frame.query('safe_full==0').to_string(index=False))
