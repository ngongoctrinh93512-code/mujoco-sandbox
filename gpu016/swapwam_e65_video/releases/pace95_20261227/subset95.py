import csv
from pathlib import Path
root=Path('../E84/handoff')
out=Path('base/handoff')
out.mkdir(exist_ok=True,parents=True)
for k,cols in [('points','flight route lap gate geometry vpre vlate height v seconds pp seconds55 pp55 mode55'),('pairs','flight route lap gate exposure seconds day')]:
    rows=[r for r in csv.DictReader(open(root/(k+'.csv'))) if r['route']=='long' and r['gate']=='20' and (r['exposure']=='vlate' if k=='pairs' else r['geometry']=='axis')]
    with open(out/(k+'.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols.split(),extrasaction='ignore');w.writeheader();w.writerows(rows)
