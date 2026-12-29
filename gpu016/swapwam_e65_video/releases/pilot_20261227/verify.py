from pathlib import Path
import os,shutil,tempfile,subprocess,sys
import numpy as np,pandas as pd
from limited import LocalHistory
os.chdir(Path(__file__).resolve().parent)
def reject(fn):
    try:fn()
    except ValueError:return
    raise AssertionError('accepted invalid input')
m=LocalHistory()
xy=np.array([[0.,0.],[3.01,0.]]);h=np.array([15.,15.])
assert np.isnan(m.read(0.,xy,h)[0]).all()
for i in range(6):
    a=xy[:1].copy()
    m.finish(i,a,h[:1],np.array([i+3.]))
    a[:]=100.
assert len(m.past)==5
v,n,d,c=m.read(6.,xy,h)
assert n.tolist()==[5,0] and v[0]==6 and np.isnan(v[1]) and not c.any()
reject(lambda:m.read(5.,xy,h))
reject(lambda:m.finish(4.,xy,h,h))
rgb=np.ones((128,256,3),np.uint8)
reject(lambda:m.video(6.,7.,rgb))
for i in range(17):
    t=6+i*.25
    m.video(t,t,rgb)
    if i<16:assert m.clip(t) is None
rgb[:]=0
assert m.clip(10.).min()==1 and m.clip(10.3) is None
reject(lambda:m.clip(9.9))
reject(lambda:m.video(11.,9.,rgb))
reject(lambda:m.finish(9.,xy,h,h))
reject(lambda:m.clip(float("nan")))
m.finish(11.,xy,h,h)
assert m.clip(11.) is None
for k in ['support','results']:
    df=pd.read_csv(k+'.csv')
    extra=pd.read_csv('extra_'+k+'.csv')
    if k=='results':extra=extra[extra.model.isin(df.model)]
    pd.testing.assert_frame_equal(df,extra[df.columns].reset_index(drop=True))
s=pd.read_csv('support.csv')
assert len(s)==671 and (s[s.order==1].five==0).all() and (s.five>=s.three).all() and (s.three>=s['last']).all()
assert (s['five']<=s.radar).all()
d=pd.read_csv('decisions.csv')
assert d.groupby('arm').k.nunique().eq(36).all() and not d.duplicated(['k','arm']).any()
assert d[d.arm=='video'].a.sum()==0
u=d.pivot(index='k',columns='arm',values='u')
assert (u.nominal>u.slow).sum()==35
with tempfile.TemporaryDirectory() as t:
    for f in ['obs.npz','judge.npz','video.py']:shutil.copy(f,t)
    subprocess.run([sys.executable,'-Bu','video.py'],cwd=t,stdout=subprocess.DEVNULL,check=True)
    for f in ['decisions.csv','video_summary.csv','video_sites.csv']:
        pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(Path(t)/f),check_exact=False,atol=1e-7,rtol=1e-6)
print("PASS 671 load passes / 4 resets / timestamp & unknown guards / 36 x 2 video branch replay / 3 site folds",flush=True)
