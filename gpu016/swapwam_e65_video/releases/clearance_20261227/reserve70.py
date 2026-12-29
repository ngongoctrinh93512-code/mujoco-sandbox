"""Offline assessment of reserve tradeoffs. Score at every decision before joining outcomes."""
from pathlib import Path
import numpy as np,pandas as pd,sys,json
sys.path.insert(0,'../E66/policy')
sys.path.insert(0,'../E69/work')
from rules import risk
from pack_rule import reserve
issued=pd.read_csv('../E67/issued.csv').sort_values(['rid','trip'])
def probabilities(home,soc):
    h=np.zeros((5,6),np.float32);hist=[]
    for j,x in enumerate(soc):
        if j:hist.append(float(soc[j-1]-x))
        h[:-1]=h[1:].copy();h[-1]=[1,0,0,hist[-1] if j else 0,x,0]
        o=dict(history=h,home=[int(home=='short')],clocks=[0,0,0],instruments=[0]*6+[x])
        yield (float(x),risk(o,'fixed'),risk(o,'adaptive'),reserve(home,x,hist)[1])
pred=[]
for (line,rid),q in issued.groupby(['route','rid']):
    soc=q.soc.tolist();out=list(probabilities(line,soc))
    for j,v in enumerate(out):
        assert list(probabilities(line,soc[:j+1]))[-1]==v
        pred.append((line,rid,j+1,*v))
keys=['route','rid','lap'];vals=['anchor','fixed','adaptive','pack']
f=pd.DataFrame(pred,columns=keys+vals)
u=pd.read_csv('../E69/all_alerts.csv')
b=f.merge(u,on=keys,validate='1:1',suffixes=('','_ref'))
for col in vals:assert np.allclose(b[col],b[col+'_ref'])
assert len(b)==len(u)==len(f)==341
# The test conditions on an observed departure followed by landing. Other outcomes are censored.
v=b[b.verifiable]
assert len(v)==v.rid.nunique()==92 and (v.soc_end<20).sum()==22
rows=[]
for line,allrows in [('short',b[b.route=='short']),('long',b[b.route=='long']),('both',b)]:
    g=allrows[allrows.verifiable];low=g.soc_end<20
    for name in vals[1:]:
        for ratio in [1,2,5,10,20,30]:
            threshold=1/(1+ratio);alarm=g[name]>=threshold
            alerts=int(alarm.sum());fn=int((low&~alarm).sum());fp=int((~low&alarm).sum())
            rows.append(dict(line=line,method=name,ratio=ratio,threshold=threshold,all_n=len(allrows),issued=int((allrows[name]>=threshold).sum()),n=len(g),low=int(low.sum()),alerts=alerts,miss=fn,fp=fp,penalty=ratio*fn+fp))
c=pd.DataFrame(rows)
c.to_csv('sensitivity.csv',index=False)
b[keys+vals+['verifiable','soc_end','category']].to_csv('alerts.csv',index=False)
print(c.query("method=='adaptive' and ratio>=5")[['line','ratio','n','low','alerts','miss','fp','issued']].to_string(index=False))
print(c.query("line=='both' and ratio==5")[['method','alerts','miss','fp']].to_string(index=False))

