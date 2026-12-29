"""Choose once from 14 sites. No access to any test result directory is needed."""
from transport import *
import transport as tr
import hashlib
def train(limit):
    best,cvdata=cv(limit,VARS)
    cond=scenarios(tr.TT)
    prep=design(np.arange(len(tr.T)),cond,limit)
    choices={};forecast={}
    def record(name,score):
        assert score.shape==(30,limit) and np.isfinite(score).all()
        choices[name]=[arms[i] for i in score.argmax(1)]
    for name in VARS:
        t=transition(prep,kernels(name,tr.T))
        scores,diagnostics=project(t,*best,limit=limit)
        record(name,scores);forecast[name]=diagnostics
        k=int(np.argmax(np.array(cvdata['score'][name])[:,0]))
        s=project(t,*cvdata['options'][k],limit=limit)[0]
        record(name+'_tuned',s)
    # Same observed inputs but with each source route represented by a single frame sequence.
    v=tr.visual['5B_full']
    try:
        tr.visual['5B_full']=v[:,:,1:2]
        mid=transition(prep,kernels('5B_full',tr.T))
        record('center_only',project(mid,*best,limit=limit)[0])
    finally:tr.visual['5B_full']=v
    # Purely empirical source-only reference policies, based on matched weather conditions.
    yy=tr.Y[:,:,:limit]
    for ref,criteria in [('mean',yy[...,0]),('utility',yy[...,0]+120*yy[...,1]-300*yy[...,2])]:
        q=np.nanmean(criteria,1).mean(0)
        record('source_'+ref,np.tile(q,(30,1)))
    # Shared certified planning prior without a learned visual kernel.
    p=transition(prep,kernels('sensors',tr.T))
    record('power_only',project(p,0.,best[1],0.,0.,limit)[0])
    np.savez_compressed(OUT/f'pred_{limit}.npz',**forecast)
    (OUT/f'cv_{limit}.json').write_text(json.dumps(cvdata))
    return choices,best
def fit_all():
    init(OUT/'full.npz')
    data={'primary':'15/5B_full','metric':'mean_net_schemeA','actions':{},'settings':{},
          'order':[(tr.S[j],b,w) for j,b,w in scenarios(tr.TT)]}
    for n in (7,15):
        z,config=train(n);data['settings'][n]=config
        data['actions'].update({str(n)+'/'+k:a for k,a in z.items()})
    assert len(data['order'])==30
    for k,a in data['actions'].items():assert len(a)==30 and set(a)<=set(arms)
    for a in arms:data['actions']['fixed/P'+str(a)]=[a]*30
    files=['transfer/full.npz','code/transport.py','code/source_pack.py','code/cold_lock.py','code/heldout.py','encoder/actors.json','code/confirm.json']
    data['sha256']={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files}
    return data
if __name__=='__main__':
    lockfile=OUT/'lock.json'
    data=fit_all()
    if lockfile.exists():assert load(lockfile)==json.loads(json.dumps(data))
    else:lockfile.write_text(json.dumps(data,indent=1,allow_nan=False))
    print('locked',len(data['actions']))

