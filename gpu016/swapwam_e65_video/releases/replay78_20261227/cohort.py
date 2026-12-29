"""Offline selection only. No target trajectories in the controller workspace."""
from pathlib import Path
import csv,json,shutil,hashlib
d=Path('donor')
cases=[];skip=[]
for row in csv.DictReader((d/'manifest.csv').open()):
    f=row['rid']+'.json';kg=json.loads((Path('../E70/runtime/scenario')/f).read_text())['loads'][0]
    if row['pair_ok']!='True' or not 5<=kg<=93.4:
        skip.append([row['rid'],kg,row['reason'] if row['pair_ok']!='True' else 'out_of_range'])
        continue
    assert row['first_kind']=='transport' and float(row['prior_before_launch_s'])>0 and float(row['site_m'])<=10
    hist=d/'history'/f
    if row['rid']=='R3389476488':assert hist.read_bytes()==Path('history',f).read_bytes()
    shutil.copyfile(hist,Path('history',f))
    cases.append((row['rid'],kg,hashlib.sha256(hist.read_bytes()).hexdigest()))
assert len(cases)==48 and len(skip)==5
with open('omit.csv','w') as f:
    w=csv.writer(f);w.writerow(['case','kg','why']);w.writerows(skip)
with open('cohort.csv','w') as f:
    w=csv.writer(f);w.writerow(['case','kg','source','host','group'])
    for i,(rid,kg,h) in enumerate(cases):
        w.writerow([rid,kg,h,16 if rid=='R3389476488' or i%2==0 else 14,'pilot' if rid=='R3389476488' else 'cohort'])
print(len(cases),skip)
