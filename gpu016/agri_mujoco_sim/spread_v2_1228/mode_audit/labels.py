from pathlib import Path
import hashlib,pandas as pd
root=Path(__file__).resolve().parent
script=root.parent/'micro.py'
ns={'__file__':str(script)}
exec(script.read_text().split('# Last 20%')[0],ns)
a=ns['a'].copy()
a['fid']=a.rid.map(lambda s:hashlib.sha256(s.encode()).hexdigest()[:16])
s=pd.read_csv(root/'server_labels.csv.gz',names=['fid','hand','label']).drop_duplicates()
assert (s.hand==s.label.eq(1)).all() and s.fid.is_unique
d=s[['fid','label']].merge(a[['fid','label']],on='fid',how='outer',suffixes=('_16','_local'),validate='1:1')
print(pd.crosstab(d.label_16.fillna(-1),d.label_local.fillna(-1)),flush=True)
d=d.merge(pd.read_parquet(root/'frames.parquet',columns=['fid']),on='fid',validate='1:1')
d.to_parquet(root/'labels.parquet',index=False)
