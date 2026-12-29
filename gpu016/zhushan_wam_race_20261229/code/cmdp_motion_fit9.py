"""Cross-fit prospective motions, keeping the future onboard series only on the label side."""
from cmdp_motion9 import encode,decode,base,fit,infer,Motion
from cmdp_motion_trace9 import D,validate
from cmdp_report import csvwrite
import json,numpy as np,hashlib,time
from pathlib import Path

def load():
    data=dict(np.load('cmdp_dynamic5/data.npz'))
    n=len(data['t']);left=np.full(n,np.nan);truth=np.full((n,16,5),np.nan)
    contacts=[]
    for file in validate():
        r=json.loads(file.read_text())
        replay=json.loads((D/file.name).read_text())
        for i,j in [('total_kg','kg'),('energy','wh'),('seconds','seconds')]:
            assert abs(replay[i]-r[j])<1e-6
        credit=[e for e in replay['events'] if e['stage']=='credit']
        assert len(r['decisions'])==len(credit)==len(replay['records'])
        for j,(event,record) in enumerate(zip(credit,replay['records'])):
            contacts.append(dict(site=r['site'],k=r['k'],lap=j+1,contact=int(event['contact']),
                tip_m=event['tip_m'],mass=record['payload_kg'],tension_N=event['tension_N']))
        with np.load(D/(file.stem+'.npz')) as src:
            a=src['rows'];assert int(src['group'])==r['seed']
        # Map keys to the half-second sensor stream. Only score full 8-second windows.
        ix=np.flatnonzero(data['group']==r['seed'])
        assert len(ix)>0 and all(data['k'][ix]==r['k'])
        commands={c['t']:(k,c) for k,leg in enumerate(r['legs']) for c in leg['commands']}
        rows={t:i for i,t in enumerate(a[:,0])}
        for i in ix:
            t=data['t'][i];j=rows[t];l,c=commands[t]
            assert c['t']==t and a[j,1]==l
            assert abs(a[j,4]-c['dem_relative'])<1e-4
            assert abs(a[j,5]-c['vxy'])<1e-4 and abs(a[j,6]-c['vz'])<1e-5
            assert abs(a[j,7]-c['rad'])<1e-4 and abs(a[j,9]-c['ten'])<1e-4
            left[i]=c['remaining']
            q=a[j+1:j+17]
            assert len(q)==16 and (q[:,1]==l).all() and np.allclose(q[:,0]-t,np.arange(1,17)*.5)
            sign=-1. if c['loaded'] else 1.
            truth[i]=np.column_stack([(q[:,2:4]-a[j,2:4])*sign,q[:,5],q[:,6],q[:,4]])
    assert np.isfinite(truth).all() and np.isfinite(left).all() and (left>=0.).all()
    csvwrite(D/'receipts.csv',contacts)
    print('received',sum(c['contact'] for c in contacts),'of',len(contacts),'scoring only')
    return data,left,truth

def predict(e,a,p,left,observed,group,site,k,split):
    b,x=base(e,a,p,left)
    y=decode(encode(a,observed))
    out=np.full_like(a,np.nan)
    ledger=[]
    # Cross-fit training rows by battery for downstream models, then fit k=0,1
    # together to predict k=2 calibration and k=3..5 evaluation.
    for tag in ['same'] if split=='same' else sorted(set(site)):
        src=(site!=tag)&(k<2)
        dest=(site==tag) if split=='route' else (k>=2)
        if split=='same':
            for g in np.unique(group[src]):
                mask=src&(group!=g)
                take=group==g
                r=fit(x[mask],(y-b)[mask])
                out[take]=infer(a[take],left[take],b[take],x[take],r)
        assert not set(group[src])&set(group[dest])
        if split=='route':assert not set(site[src])&set(site[dest])
        assert np.isnan(out[dest]).all()
        r=fit(x[src],(y-b)[src])
        out[dest]=infer(a[dest],left[dest],b[dest],x[dest],r)
        ledger.append(dict(split=split,held=tag,n_train=int(src.sum()),n_out=int(dest.sum()),
             training=' '.join(map(str,np.unique(group[src]))),out=' '.join(map(str,np.unique(group[dest])))))
        if split=='same':np.savez_compressed(D/'motion.npz',**r)
    assert np.isfinite(out).all() and np.array_equal(out[:,:,[0,5]],a[:,:,[0,5]])
    return out,ledger

def summary(z,products,truth,rows,dest=D):
    def measures(p,y):
        v=np.abs(p-y)
        return dict(**{m:s for m,s in zip(['fwd_m','lat_m','speed_mps','vz_mps','height_m'],v.mean((0,1)))},
            height_p95=np.quantile(v[:,:,4],.95),fwd_p95=np.quantile(v[:,:,0],.95),
            height_under_p95=np.quantile(np.maximum(0,y[:,:,4]-p[:,:,4]),.95))
    for direction in ['both','out','back']:
        for site in ['pooled',*np.unique(z['site'])]:
            test=(z['k']>=3)&((site=='pooled')|(z['site']==site))&((direction=='both')|(z['leg']==direction))
            for mode,pr in products.items():
                pp=decode(pr[test]);y=truth[test]
                for h,j in [(3,5),(5,9),(8,15),('all',None)]:
                    jj=slice(None) if j is None else slice(j,j+1)
                    rows.append(dict(site=site,leg=direction,model=mode,horizon=h,n=int(test.sum()),**measures(pp[:,jj],y[:,jj])))
    res=[]
    for g in sorted(set(z['group'][z['k']>=3])):
        mask=z['group']==g
        for mode,pr in products.items():
            res.append(dict(site=z['site'][mask][0],group=g,model=mode,n=int(mask.sum()),**measures(decode(pr[mask]),truth[mask])))
    csvwrite(dest/'packs.csv',res)
def main():
    z,left,obs=load()
    e=z['ego'].astype(float);a=z['previous'].astype(float);p=z['power_kw']
    train=z['k']<2;test=z['k']>=3
    assert len(set(z['group'][train]))==6 and test.sum()==1462
    b,_=base(e,a,p,left)
    hold=np.zeros_like(b)
    hold[:,:,0]=np.minimum(left[:,None],e[:,4:5]*15*(np.arange(1,17)*.5))
    hold[:,:,2:]=e[:,None,[4,3,7]]*[15.,10.,40.]
    seq=dict(command=a,persist=encode(a,hold),inertia=encode(a,b))
    ledger=[]
    for split in ['route','same']:
        seq[split],audit=predict(e,a,p,left,obs,z['group'],z['site'],z['k'],split)
        ledger.extend(audit)
        # Repeat with held labels unavailable. Fit cannot use them even as a normalizer.
        fake=obs.copy();fake[~train]=np.nan
        alt,_=predict(e,a,p,left,fake,z['group'],z['site'],z['k'],split)
        assert np.array_equal(seq[split],alt)
    model=Motion(D/'motion.npz')
    ms=[]
    for i in np.flatnonzero(~train):
        start=time.perf_counter()
        q=model(e[i],a[i],p[i],left[i])
        ms.append((time.perf_counter()-start)*1e3)
        assert np.allclose(q,seq['same'][i],atol=1.e-6)
    timing=dict(n=len(ms),median_ms=np.median(ms),p95_ms=np.quantile(ms,.95),max_ms=max(ms))
    print(timing,flush=True)
    (D/'timing.json').write_text(json.dumps(timing,indent=2)+'\n')
    summary(z,seq,decode(encode(a,obs)),rows:=[])
    csvwrite(D/'summary.csv',rows);csvwrite(D/'folds.csv',ledger)
    for row in rows:
        if row['site']=='pooled' and row['leg']=='both' and row['horizon'] in ['all',8]:print(row,flush=True)
    np.savez_compressed(D/'predictions.npz',group=z['group'],t=z['t'],**{k:seq[k].astype(np.float32) for k in ['route','same']})
if __name__=='__main__':main()
