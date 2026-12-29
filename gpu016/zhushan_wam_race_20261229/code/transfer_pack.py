"""Retrospective six-site separation. Only a standardized probe from each target site."""
from fit_world import *
from lock import MODES
# The input package is independent of any new outcomes and drops the 6 sites from Y.
tr=np.array([i for i,s in enumerate(S) if s not in SIX])
te=np.array([S.index(s) for s in SIX])
assert len(tr)==14 and not set(tr)&set(te)
x=[]
for s in S:
    p=Z[s]['probe'];r=Z[s]['rows'][0][0]
    x.append([p['d'],p['gain'],p['span'],*p['rad'],r['end_soc_pct'],r['energy_wh']/max(r['laps'],1),r['max_swing_deg'],r['laps']])
def weather(w):
    return np.c_[weatherfeat(w),np.array(w)[:,2:]]
q=np.array([w for j,b,w in new_conditions() if S[j] in SIX])
who=np.array([j for j,b,w in new_conditions() if S[j] in SIX])
pack=dict(x=np.array(x),tr=tr,te=te,who=who,w=weather(W0),q=weather(q),labels=Y[tr][...,[0,2,3]],arm=M[:7][:,[0,2,3]])
for m in MODES:
    if m=='sensors':continue
    a=features(m)[:,:7,:276]
    pack[m]=np.concatenate([a,a-a[:,:1]],axis=2)
assert pack['labels'].shape==(14,7,6,3)
np.savez_compressed('encoder/transfer.npz',**pack)

