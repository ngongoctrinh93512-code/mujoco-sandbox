"""Post hoc decision sensitivity, no feedback to actions. The grid is not a safety rule or calibrated probability."""
from pathlib import Path
import csv,json,math,sys,os
os.chdir(Path(__file__).resolve().parent)
assert __debug__
def read(name):
    with open(name) as f:return list(csv.DictReader(f))
def run():
    rows=[]
    for r in read('fair_cases.csv'):
        x=json.loads(Path('fair/runs',r['case']+'_'+r['policy']+'_3_4298_no_render.json').read_text())
        t=x['records'];m=x['metrics']
        assert m['finished'] and len(t)>0 and m['delivered']==3
        caught=[s for s in t if s[1]=='hook'];signed=[s for s in t if s[1]=='receipt']
        assert len(caught)==len(signed)==3
        for a,b in zip(caught,signed):assert a[0]<b[0] and a[2:4]==b[2:4]
        loaded_s=sum(b[0]-a[0] for a,b in zip(caught,signed))
        loaded_wh=sum(b[-1]-a[-1] for a,b in zip(caught,signed))
        landed=[s[4] for s in t if s[1]=='land']
        assert len(landed)==m['swaps']+1
        row=dict(case=r['case'],rule=r['policy'],swaps=m['swaps'],min_landing=min(landed),margin=min(landed)-20,
          hook_receipt_s=loaded_s,hook_receipt_wh=loaded_wh,other_s=m['seconds']-loaded_s,other_wh=m['wh']-loaded_wh,
          total_s=m['seconds'],total_wh=m['wh'],**{'below_minus_'+str(k):int(min(landed)-k<20) for k in [0,3,5,10,15]})
        rows.append(row)
    assert len(rows)==10
    p='sensitivity.csv'
    if '--write' in sys.argv:
        with open(p,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    prior=read(p);assert len(prior)==len(rows)
    for a,b in zip(prior,rows):
        for k,v in b.items():
            if type(v)==str:assert v==a[k]
            else:assert abs(v-float(a[k]))<1e-6
    print('PASS landing and sensitivity',len(rows))
if __name__=='__main__':run()

