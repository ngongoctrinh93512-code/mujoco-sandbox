import pandas as pd,numpy as np,json,time
from pathlib import Path
for i in range(100):
 if 'COMPLETE' in Path('pilot.log').read_text() or 'Traceback' in Path('pilot.log').read_text():break
 time.sleep(1)
if 'Traceback' in Path('pilot.log').read_text():print(Path('pilot.log').read_text()[-1500:]);exit()
a=pd.read_parquet('stats/internal.parquet')
print(a[['frames','hn','gps','laps','anchor','move','load','hjump','base','both','strong']].sum())
def desc(g):
 def ht(c):
  h=g[c+'peak'];s=g[c+'s2']
  return '%d/%d | %d >35:%d >120:%d %.2f%% p50:%.1f'%((h>30).sum(),h.count(),(s>30).sum(),(s>35).sum(),(s>120).sum(),100*g[c+'30'].sum()/max(1,g[c+'n'].sum()),s.median())
 print(len(g),g.account.nunique(),[(c,ht(c)) for c in ['h','g','c','r']]);print('dual',sum(g.dual>30),g.dual.count(),g[['errh','errg','errc']].median().round(1).values,'load',[(c,sum(g['l'+c+'s2']>30)) for c in 'hgcr'])
print('all rel_h',a.hmax.count(),sum(a.hmax>30),sum(a.hmax>120))
print('dem only',len(a[a.base]),sum(a[a.base].gs2>30),sum(a[a.base].gpeak>30))
for k,s in [('all',a.both),('T100S',a.both&a.model.eq('T100S')),('strong',a.strong),('original',a.both&a.indexed.notna())]:
 print(k); desc(a[s])
for k in ['02','24']:
 sub=a[a.indexed=='A0058_S00'+k];print(k,len(sub),sub.anchor.gt(0).sum(),sub.base.sum(),sub.both.sum(),sub.strong.sum())
 b=a[a.both & a.patch.eq('A0058_S00'+k)]
 print('best site',len(b))
 for r in [10,20,30,50,100]:
  filt=a['d'+k]<r;print(r,filt.sum(),(a.base&filt).sum(),(a.both&filt).sum())
 print('site');desc(b)
 print('20m');desc(a[a.both & (a['d'+k]<=20)])
 print('indexed');desc(sub[sub.both])
 print(sub[['d'+k,'gpeak','hpeak','cpeak','rpeak','rad100','move','cover','frames','z0']].quantile([0,.1,.5,.9,1.]).round(2).to_string())
