from pilot import *
a=pd.read_parquet(out/"internal.parquet").join(pd.read_parquet(out/"extra.parquet"),rsuffix='_band')
l=pd.read_parquet(out/"targetlegs.parquet")
g=a[a.both&a.model.eq('T100S')]
audit=json.loads((raw/'scan.json').read_text())
audit['all_valid_h']=int(a.hmax.count()); audit['all_hgt30']=int((a.hmax>30).sum())
audit['t100s_all']=int((a.model=='T100S').sum());audit['t100s_valid_h']=int(a[a.model=='T100S'].hmax.count());audit['t100s_hgt30']=int((a[a.model=='T100S'].hmax>30).sum())
audit['base']=int(a.base.sum());audit['all_both']=int(a.both.sum());audit['T100S']=len(g)
audit['T100S_account']=int(g.account.nunique());audit['T100S_patch']=int(g.patch.nunique())
audit['n_legs']=len(l);audit['n_leg_flights']=int(l.id.nunique());audit['n_groups']=int(l.cluster.nunique())
for k in target:
 v=a[a.indexed==k];audit[k]=[len(v),int(v.base.sum()),int(v.both.sum()),int((v.base&(v.dual>30)).sum()),int((l[k[-2:]]<=20).sum())]
print(audit)
rows=[];data={}
fields=['h','g','c','r']
for name,f in [('primary',g),('all_types',a[a.both]),('strong',g[g.strong]),('stable',g[g.strong&((g.hmax-g.f10).abs()<=2)]),('index',a[a.both&a.indexed.notna()]),('dem',a[a.base]),('02',a[a.base&(a.indexed=='A0058_S0002')]),('24',a[a.base&(a.indexed=='A0058_S0024')]),*g.groupby('patch')]:
 k=dict(group=name,flights=len(f),accounts=f.account.nunique(),patches=f.patch.nunique(),frames=f.frames.sum(),both=f.both.sum())
 for c in fields:
  if c=='c' and name in ['dem','02']:continue
  k[c+'valid']=int(f[c+'n'].sum());k[c+'overframes']=int(f[c+'30'].sum())
  k[c+'frames_frac']=f[c+'30'].sum()/max(1,f[c+'n'].sum())
  k[c+'any']=(f[c+'peak']>30).sum()
  k[c+'median']=f[c+'s2'].median()
  for thr in [25,30,35,40,50,60,80,100,120,150]:k[c+str(thr)]=(f[c+'s2']>thr).sum()
 for c in ['travelrad','travelpair','travelagree','cargopair','cargoagree']:
  for v in [30,35,40]:k[c+str(v)]=(f[c]>v).sum()
 for c in 'hgc':k['error'+c]=f['offset'+c].median()
 k['fallback']=(f.capless>0).sum();k['over55']=f.switch.sum()/max(f.capless.sum(),1)
 if name in ['primary','strong','stable','02','24']:
  print(name,len(f),[int(k[c]) for c in ['h30','g30','travelrad30','travelpair30','travelagree30','travelagree35','cargopair30','cargoagree30']],k.get('c30'),k.get('c35'),k['fallback'],round(k['over55'],3),f[['offseth','offsetg','offsetc']].median().round(1).tolist())
 rows.append(k)
 data[name]={c:[int((f[c+'s2']>u).sum()) for u in range(0,201)] for c in 'hgc' if c!='c' or name not in ['02','dem']}
pd.DataFrame(rows).to_csv(out/'flight_summary.csv',index=False,float_format='%.6f')
(out/'curves.json').write_text(json.dumps(data))
legs=[]
for m,f in [('all',l),*l.groupby('mode')]:
 d=dict(mode=m,n=len(f),flights=f.id.nunique(),clusters=f.cluster.nunique(),profiles=(f.latmax<10).sum())
 for c in ['gs2','cs2','rs2','hs2','rung','runc','runr','simul','agree']:
  d[c+'30']=(f[c]>30).sum()
  d[c+'35']=(f[c]>35).sum()
  d[c+'count']=f[c].count()
 for c in 'hgcr':
  d['spread'+c]=f['spread'+c].median()
  d['med'+c]=f['med'+c].median()
  z=f.groupby('cluster')[c+'s2'].median()
  d['group'+c]=(z>30).sum()
  d['any'+c]=(f[c+'peak']>30).sum()
  d['p'+c]=f[c+'30'].sum()/f[c+'n'].sum()
 print(m,len(f),f.id.nunique(),f.cluster.nunique(),[int(d[c]) for c in ['gs230','cs230','rs230','hs230','rung30','runc30','simul30','agree30','groupg','groupc']],f[['spreadh','spreadg','spreadc','spreadr','medh','medg','medc','medr']].median().round(2).tolist())
 legs.append(d)
pd.DataFrame(legs).to_csv(out/'leg_summary.csv',index=False,float_format='%.6f')
(out/'scope.json').write_text(json.dumps(audit,indent=1))
q=['gpeak','cpeak','hpeak','gs2','cs2','hs2','travelrad','travelpair','travelagree','cargopair','cargoagree']
g[q].reset_index(drop=True).to_csv(out/'audit_flights.csv',index=False,float_format='%.8f')
l[['mode','cluster','gs2','cs2','hs2','rs2','simul','agree','rung','runc']].to_csv(out/'audit_legs.csv',index=False,float_format='%.8f')
print('PASS')
