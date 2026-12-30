import json,csv,itertools,numpy as np
from pathlib import Path
from trace_io import save
cat=json.loads(Path('catalog.js').read_text()[15:-1]);assert len(cat)==605
audit=json.load(open('checks/trace_equivalence.json'))
checks={x['id']:x for x in audit['checks']}
keys=['mat','q','rpm','h','v'];labels=['width_m','centroid_m','right_pct']
by={};allrows=[]
for c in cat:
 if c['kind']!='factor':continue
 x=checks[c['id']];metrics=x['full'];c['full']=metrics
 key=tuple(c[z] for z in keys)
 by.setdefault(key,{})[(c['disc'][0]+c['air'][0]).upper()]=metrics
 allrows.append({k:c[k] for k in keys+['id','disc','air']}|dict(n=x['full_n'])|metrics|{'sample_'+k:x['sample'][k] for k in labels})
assert len(by)==48 and len(allrows)==192
def write(name,rows):
 with open('checks/'+name+'.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
write('factors',allrows)
rows=[]
for key,vals in sorted(by.items()):
 o=dict(zip(keys,key))
 for metric in labels:
  a,b,c,d=[vals[k][metric] for k in ['CC','CF','FC','FF']]
  disc=((c-a)+(d-b))*.5;air=((b-a)+(d-c))*.5
  assert abs(d-a-disc-air)<1e-10
  for k,y in zip(['CC','CF','FC','FF','delta','disc','air','interaction'],[a,b,c,d,d-a,disc,air,d-c-b+a]):o[metric+'_'+k]=y
 rows.append(o)
write('decomposition',rows)
def report(m):
 return {s:np.mean([x['width_m_'+s] for x in m]) for s in ['delta','disc','air','interaction']}|{'abs_air_fraction':sum(abs(x['width_m_air']) for x in m)/sum(abs(x['width_m_air'])+abs(x['width_m_disc']) for x in m),'n':len(m),'air_larger':sum(abs(x['width_m_air'])>abs(x['width_m_disc']) for x in m)}
out={str(h):report([x for x in rows if h==0 or x['h']==h]) for h in [0,3.5,7,15]}
print(out)
save('checks/attribution.json',out);save('catalog.js',cat,'window.CATALOG=')
