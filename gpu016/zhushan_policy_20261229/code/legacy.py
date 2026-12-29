"""Tabulate the original archive independently. No comparison across controller versions."""
import json,pandas as pd,os,hashlib
from pathlib import Path
src=Path(os.environ['BASE'])/'out/p0_p1_final/table3_p03_controlled_and_p1_tournament.json'
z=json.load(open(src))
d=pd.DataFrame(z['episodes'])
assert len(d)==480 and d.groupby('policy').size().eq(30).all()
s=d.groupby('policy').agg(n=('site','size'),sites=('site','nunique'),passed=('safe_pass','sum'),contact=('true_phys_collision','sum'),net=('net_yuan_per_h_schemeA','mean'))
s.to_csv('results/legacy.csv')
Path('results/legacy.sha256').write_text(hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name+'\n')
print(s.round(2))
