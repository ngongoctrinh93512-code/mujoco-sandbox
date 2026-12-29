from pathlib import Path
import glob,hashlib,json,sys
pats=['/data/'+p+'/**/flight_records_all.json' for p in ('dji_incremental_20261024/outputs','dji_five_20261121','dji_huang_20261121','dji_zhang_20261208','zh_dji_121_17pilots')]+['/data/zh_dji_yuxiaowei_spread_10hz/lists/*.json']
for pat in pats:
 files=glob.glob(pat,recursive=True)
 print(pat,len(files),file=sys.stderr,flush=True)
 for path in files:
  for x in json.loads(Path(path).read_text()):
   if isinstance(x,dict) and x.get('usage_type')==1 and x.get('serial_number') and x.get('manual_mode') in (True,False) and x.get('mode_name') in (1,4):
    print(hashlib.sha256(x['serial_number'].encode()).hexdigest()[:16],int(x['manual_mode']),x['mode_name'],sep=',')
