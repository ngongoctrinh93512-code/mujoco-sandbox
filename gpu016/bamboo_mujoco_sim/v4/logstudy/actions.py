import numpy as np,pandas as pd
from pathlib import Path
import sys
sys.path.insert(0,'std')
from extract import parse,val,sub
q=pd.read_csv('quality.csv').set_index('code')
sm=pd.read_csv('sample.csv').set_index('code')
L=Path('/data/zh_dji_session41/raw')
out=[]
for c,r in q.iterrows():
 if c=='ref':continue
 x=pd.read_csv('observed/'+c+'.csv')
 t=x.t_s.to_numpy()
 a=[sub(parse(f),2) for f in parse((L/(c+'.bin')).read_bytes())[2]]
 xy=np.array([[val(z,1),val(z,2)] for z in a])
 tm=np.array([val(sub(parse(f),1),28) for f in parse((L/(c+'.std')).read_bytes())[1][:len(a)]]).round(3)
 sel=~pd.Series(tm).duplicated(keep='last')
 assert np.allclose(t,tm[sel])
 xy=xy[sel]
 xy=(xy-xy[0])*[111319*np.cos(np.deg2rad(xy[0,1])),110900]
 R=np.linalg.norm(xy,axis=1);radius=R.max()
 h=x.height_m.values;load=x.load_proxy_kg.rolling(7,center=True,min_periods=3).median().values
 turns=[];i=0
 while i<len(t):
    start=np.flatnonzero(R[i:]>.65*radius)
    if not len(start):break
    b=start[0]+i
    end=np.flatnonzero(R[b:]<.35*radius)
    if not len(end):break
    i=b+end[0]
    turns.append((b,i))
 for n,(b,i) in enumerate(turns):
    last=turns[n+1][0] if n+1<len(turns) else len(t)-1
    rec=dict(code=c,model=r.model,year=int(sm.loc[c,'year']),lap=n+1,matched=len(turns)==int(r.lap),classified='no_load_marker')
    out.append(rec)
    if not rec['matched']:continue
    ix=np.arange(b,i)
    ix=ix[(load[ix]>=20)&(R[ix]>.68*radius)]
    # Sustained weight proxy above 20kg after a low baseline.
    cand=[j for j in ix if (load[j:j+20]>=20).sum()>=16 and (load[max(0,j-80):j]<10).sum()>=8]
    if not cand:continue
    k=cand[0]
    off=np.flatnonzero(load[i:last]<10)
    stop=next((j+i for j in off if (load[i+j:i+j+15]<10).sum()>=10),None)
    if (np.diff(t[k:i+1])>.5).any():rec['classified']='gap';continue
    dx=np.linalg.norm(xy[k:i]-xy[k],axis=1)
    progress=h[k:i]-h[k]
    rec['start_s']=t[k];rec['height_at_pick']=h[k]
    for z in [3,5,10]:
        ix=np.flatnonzero(progress>=z)
        if len(ix):
            rec['xy_at_'+str(z)]=dx[:ix[0]+1].max()
        di=np.flatnonzero(dx>=z)
        if len(di):rec['up_at_'+str(z)]=progress[di[0]]
    rec['classified']='vertical_first' if rec.get('xy_at_5',np.inf)<=2 else ('mixed' if 'xy_at_5' in rec else 'no_5m_rise')
    if stop is None or stop<=k or (np.diff(t[k:stop+1])>.5).any():continue
    # Analyse altitude loss between the post-pick peak and low-load transition.
    path=np.linalg.norm(xy[k:stop+1]-xy[stop],axis=1)
    D=path[0];peak=np.argmax(h[k:stop+1]);drop=h[k+peak]-h[stop]
    if drop<10 or D<40 or R[stop]>.4*radius:continue
    limit=np.flatnonzero(path<=.2*D)
    if not len(limit):continue
    j=limit[0];rec['drop_m']=drop
    rec['drop_late_share']=(h[k+j]-h[stop])/drop if j>=peak else 1.
    rec['release_s']=t[stop];rec['height_at_release']=h[stop]
    rec['pickup_above_release_m']=h[k]-h[stop]
    rec['loaded_peak_m']=h[k+peak]
df=pd.DataFrame(out)
df.to_csv('actions.csv',index=False,float_format='%.3f')
print('matched',df.matched.sum(), 'of',len(df))
print(df.groupby(['model','year','classified']).size())
print(df.groupby(['model','year'])[['xy_at_5','up_at_5','drop_late_share','pickup_above_release_m','drop_m']].median().round(1))
print('late',df.drop_late_share.count(),(df.drop_late_share>=.7).sum(),(df.drop_late_share<.3).sum())
print('year variation',pd.crosstab(df.year,pd.cut(df.drop_late_share,[-5,.3,.7,1.1])))
print('same site multi year',sum(sm.loc[df.code].groupby('site_id').year.nunique()>1))
