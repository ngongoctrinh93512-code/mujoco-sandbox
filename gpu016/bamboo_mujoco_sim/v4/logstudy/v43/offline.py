"""Match existing local research exports without submitting any account information."""
import sys,os,hashlib,json
from pathlib import Path
from collections import Counter,defaultdict
import pandas as pd
from data import V4
sys.path.insert(0,str(Path('../inventory').resolve()))
from inventory import load_lift,dji_lists,norm,canon
os.umask(0o077)
plans={norm(a['account']) for f in Path('/data').glob('dji_*/manifests/account_plan.json') for a in json.load(open(f))['accounts']}
initial,ops,lifts,archive=load_lift()
base=initial|set(lifts.record_id)
assert len(base)==283501
leg=defaultdict(set);prev=defaultdict(set);catalog=set()
for k,r in zip(lifts.account,lifts.record_id):leg[k].add(r)
for p in dji_lists():
    man=json.load(open(p/'manifest.json'))
    if not man.get('complete'):continue
    rows=json.load(open(p/'flight_records_all.json'))
    if len(rows)!=man['total_count']:continue
    acct=norm(man.get('account'));catalog.add(acct)
    for a in rows:
        rid=canon(a.get('serial_number'))
        if rid in base and a.get('id') is not None:prev[acct].add(rid)
historical=set().union(*prev.values())
D=Path('/data/zh_dji_session41')
single=json.load(open(D/'pilot/list.json'))
lift2={a['serial_number'] for a in single if a.get('usage_type')==2 or a['serial_number'] in base or (a.get('delivery_work_lap') or 0)>0 or (a.get('delivery_net_weight') or 0)>0}
allids=lift2|historical
M=pd.read_parquet(next((V4.parent/'inputs/zhushan_v2').glob('02*parquet')),columns=['record_id','sample_bamboo_main'])
v2=set(M[M.sample_bamboo_main.eq(1)].record_id)
info=dict(planned=len(plans),historic_list_owners=len(catalog),historic_operation_owners=ops.account.nunique(),historic_holders=len(set(prev)|set(leg)),
          prior_holder_in_plan=len((set(prev)|set(leg))&plans),distinct_account_union=len(plans|catalog|set(ops.account)),
          prior_lift_index=len(base),prior_kml_index=len(base&archive),prior_list_ids=len(historical),candidate_ids=len(lift2),dedup_mapped=len(allids),
          prior_lifts_mapped=len(base&allids),prior_lifts_unmatched=len(base-allids),bamboo_main=len(v2),bamboo_main_mapped=len(v2&allids))
print(info)
Path('offline_summary.json').write_text(json.dumps(info,indent=2))
# Protected repository only. Record hashes allow idempotent join, never exported.
allkeys=base|allids
t=pd.DataFrame([dict(code=hashlib.sha256(k.encode()).hexdigest(),main=k in v2,old=k in base,has_kml_index=k in archive,has_saved_list=k in historical,pilot_list=k in lift2) for k in sorted(allkeys)])
t.to_parquet('private_coverage.parquet',index=False)
