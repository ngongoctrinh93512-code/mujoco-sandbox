"""Independent auditor, never imported into controller. 10 Hz input uses last completed physics step."""
from pathlib import Path
import sys,json,csv,hashlib
import numpy as np
sys.path.insert(0,'run')
from detector import Detector
read=lambda p:json.loads(p.read_text())
def audit(p):
    a=read(p);x=np.load(p.with_suffix('.npz'))['rows'];m=a['metrics'];case=a['case'];arm=a['arm']
    assert x.shape[1]==30 and np.isfinite(x).all()
    base=dict(case=case,arm=arm,path=p.name,sha=hashlib.sha256(p.read_bytes()).hexdigest(),moves=''.join(str(o['a']) for o in a['decisions']),
      success=m['finished'],delivered=m['delivered'],failure=m['failure'],wh=m['wh'],seconds=m['seconds'],kg=a['spec']['kg'][0],initial=a['spec']['initial_soc'],low=m['low'])
    if not m['finished']:
        assert not m['delivered'] and not a['receipts']
        return base
    assert [z[1] for z in a['records']]==['launch','hook','release','receipt','land']
    assert a['receipts'] and all(z[1]<=2.5 and z[2]<=.5 and z[3] and z[4] and z[5]>=100 for z in a['receipts'])
    assert all(z[1]<=1.5 and z[2]<=.25 and z[3]==2 and z[4]>=100 for z in a['landings'])
    s=x[x[:,1]>=3];u=np.flatnonzero(s[:,24]==0)[0];b=s[u-151:u];touch=s[:u][s[:u,20]>0]
    assert len(b)==151 and abs(s[u,0]-b[0,0]-.302)<1.e-5
    assert np.all(b[:,20]>0) and np.all(b[:,21]>.5*9.81*m['kg']) and np.all(b[:,22]<32*9.81)
    h=s[s[:,1]==4][0];w=s[s[:,1]==5][0]
    clear=x[(x[:,1]==2)&(x[:,24]==1)]
    base.update(impact=abs(touch[0,13]),peak=touch[:,21].max()/9.81/m['kg'],support=b[:,21].min()/9.81/m['kg'],tension=b[:,22].max()/9.81,
      wait=h[0]-s[0,0],desc=w[0]-h[0],arrival=s[0,0],arrival_wh=s[0,19],arrival_z=s[0,4],arrive_angle=s[0,23],clear_sample=clear[:,14].min(),
      before_wh=a['records'][1][-1],post_wh=m['wh']-s[u,19],max_angle=x[:,23].max())
    base['cost']=list(np.diff([0.,s[0,19],h[19],w[19],s[u,19],m['wh']]))
    t=np.arange(int(np.ceil((x[0,0]-1e-7)*10)),int(np.floor((x[-1,0]+1e-7)*10))+1)/10
    idx=np.searchsorted(x[:,0],t+1e-7,'right')-1
    assert min(idx)>=0 and (t-x[idx,0]).max()<.0201
    st=x[idx];det=Detector();ev=[]
    for stamp,row in zip(t,st):ev.extend(det.step(round(stamp,4),*row[[2,3,4,7]],max(0.,row[22]/9.81)))
    ev=[e for e in ev if e['kind']=='transport']
    base['detected']=len(ev)
    if len(ev)!=1:return base
    q=ev[0];v=np.array(a['world']['B'])[:2]-a['world']['A'][:2];D=np.linalg.norm(v);ax=v/D
    rem=D-(a['records'][1][5:7]-st[:,2:4])@ax
    i=np.where(t==q['start'])[0][0];j=np.where(t==q['end'])[0][0]
    base.update(duration=t[j]-t[i],pp=st[i,18]-st[j,18],d=D,loaded_wh=st[j,19]-st[i,19],after_low=s[u,0]-t[j])
    base['early']={}
    progress=D-rem
    for gate in [2,5,10,20,40,80,140,200]:
        n=int(np.flatnonzero((t>t[i])&(progress>=gate))[0])
        base['early'][str(gate)]=[t[n]-t[i],np.linalg.norm(st[n,5:7]),st[n,4]-st[i,4],st[n,19]-st[i,19],st[n,23]]
    for l in (140,100,80,60,40,20,10,5):
        aidx=np.flatnonzero((t>q['start'])&(rem<=l))
        if not len(aidx):continue
        n=aidx[0];v=st[n]
        for key,val in zip(('t','pp','z','v','vz','angle','wh'),(t[j]-t[n],v[18]-st[j,18],v[4]-st[j,4],np.linalg.norm(v[5:7]),v[7],v[23],st[j,19]-v[19])):
            base[key+str(l)]=val
    return base
if __name__=='__main__':
    mode,host=sys.argv[1:];ls=[]
    if mode=='prior':
        root=Path('/tmp/e84_5d2a/base')
        for r in read(Path('../choices.json')):
            if int(host)!=r['host']:continue
            for arm in ('fast','bend'):
                p=next(root/k/(r['case']+'_'+arm+'.json') for k in ['repair84','guard84','legacy','forward'] if (root/k/(r['case']+'_'+arm+'.json')).exists())
                ls.append(audit(p))
    else:
        for p in sorted(Path(mode).glob('*.json')):
            if mode=='control' and not p.name.endswith('_keep.json'):continue
            ls.append(audit(p))
    Path('time87_'+mode+host+'.json').write_text(json.dumps(ls,allow_nan=False))
    print(mode,len(ls),sum(v['success'] for v in ls),sum(v.get('detected')==1 for v in ls),flush=True)
