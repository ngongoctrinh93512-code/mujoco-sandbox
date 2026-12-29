import csv,json,numpy as np,os
from pathlib import Path
def read(p):return list(csv.DictReader(open(p)))
def save(p,rows):
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
ids=read('inventory104.csv')
data=sum([json.load(open('base/sensor104_'+str(h)+'.json')) for h in (14,16)],[])
records={(r['case'],r['method'],r['region'],r['phase']):r for r in data}
assert len(records)==len(data)==864
chron={r['case']:r for r in read(Path(os.getenv('E102','../E102'))/'chronology102.csv')}
for row in ids:
    i=row['case'];assert chron[i]['past5']==row['prior'] and float(row['lead'])>0 and i not in row['prior']
    for key in ('actual','packets'):
        assert sum(records[i,'physics','all',k][key] for k in [0,1])==int(row['packets' if key=='packets' else 'good'])
    for method in ('physics','map','history'):
        for k in (0,1):
            r=records[i,method,'all',k]
            for key in 'tp fp fn tn actual packets large'.split():
                assert r[key]==sum(records[i,method,g,k][key] for g in ('moving','station'))
for r in data:
    assert r['packets']==r['tp']+r['tn']+r['fn']+r['fp'] and r['actual']==r['tp']+r['fn']
    assert r['configured']=='empirical_3m' and r['active']=='legacy_chm' and not r['has_chm']
rows=[];effects=[]
for label,group in [('all',ids),('early',ids[:30]),('late',ids[30:])]:
    for region in ['all','moving','station']:
        for phase in ['both',0,1]:
            all_methods={}
            for method in ('physics','map','history'):
                q=[records[u['case'],method,region,k] for u in group for k in (0,1) if phase=='both' or phase==k]
                s={v:sum(x[v] for x in q) for v in ['packets','actual','tp','fn','fp','tn','history','large']}
                assert s['packets'] and s['actual']
                s.update(mae=sum(x['sumerr'] for x in q)/s['actual'],paired_mae=sum(x['sum_match'] for x in q)/s['tp'],miss=(s['fn']+s['fp'])/s['packets'])
                r=dict(group=label,region=region,phase=phase,method=method,**s);rows.append(r)
                if label=='all' and region in ['all','moving'] and phase=='both':print(r)
                all_methods[method]=q
            for metric in ['mae','miss','fp','fn']:
                v=[]
                for u in group:
                    pair=[]
                    for m in ('history','physics'):
                        ss=[a for a in all_methods[m] if a['case']==u['case']]
                        denom=sum(a['actual' if metric=='mae' else 'packets'] for a in ss)
                        if not denom:break
                        pair.append(sum(a['sumerr'] if metric=='mae' else (a['fn']+a['fp'] if metric=='miss' else a[metric]) for a in ss)/denom)
                    if len(pair)==2:v.append(pair)
                vals=np.array(v);n=len(vals)
                diff=vals[:,0]-vals[:,1]
                ix=(np.random.default_rng(104).integers(n,size=(10000,(n+2)//3,1))+np.arange(3)).reshape(10000,-1)[:,:n]%n
                lo,hi=np.quantile(diff[ix].mean(1),[.025,.975])
                effects.append(dict(group=label,region=region,phase=phase,metric=metric,n=n,ref=vals[:,1].mean(),history=vals[:,0].mean(),delta=diff.mean(),lo=lo,hi=hi,better=sum(diff< -1.e-6),worse=sum(diff>1.e-6)))
save('summary104.csv',rows);save('effects104.csv',effects)
print('cadence',sum(int(r['regular']) for r in ids)/sum(int(r['intervals']) for r in ids))
