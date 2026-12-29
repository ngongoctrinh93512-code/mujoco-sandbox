from pathlib import Path
import pandas as pd,numpy as np
import pyarrow.parquet as pq
import json,sys,re,os,collections,gc,contextlib
from time import gmtime,strftime
def norm(v):return str(v or '').strip().casefold()
def canon(v):
 s=str(v or '').strip().upper()
 return s if re.fullmatch(r'R\d+',s) else ''
def accountset(a):return set(a)-{''}
def load_lift():
 root=next(Path('/data').glob('bamboo_traj*'))
 mask='secret|login|pass|cred|session|chat|profile|设备|密码|凭据|浏览|cookie|browser|chrome|private|secrets|bak|backup|容器|cache|node_modules|tokens?'
 files=[p for p in root.rglob('*.parquet') if not re.search(mask,str(p),re.I)]
 p=next(p for p in files if p.name=='lifting_record_ids.parquet')
 lift=set(pd.read_parquet(p,columns=['record_id']).record_id.map(canon))-{''}
 d=[];g=set()
 for p in files:
    try:f=pq.ParquetFile(p)
    except:continue
    if f.metadata.num_rows<110000:continue
    if {'operation_mode','record_id','account'}<=set(f.schema.names):
        x=pd.read_parquet(p,columns=['operation_mode','record_id','account'])
        x['record_id']=x.record_id.map(canon);x['account']=x.account.map(norm)
        d.append(x)
    if {'record_id','is_primary','coordinate_status'}<=set(f.schema.names):
        x=pd.read_parquet(p,columns=['record_id'])
        g.update(x.record_id.map(canon))
 e=pd.concat(d,ignore_index=True).drop_duplicates()
 a=e[e.operation_mode=='吊运'].copy()
 return lift,e,a,g
def dji_lists():
 mask='secret|login|pass|cred|session|chat|profile|设备|密码|凭据|浏览|cookie|browser|chrome|private|secrets|bak|backup|容器|cache|node_modules|tokens?|plots'
 for root in Path('/data').glob('dji*'):
    for p,ds,fs in os.walk(root):
        ds[:]=[d for d in ds if not d.startswith('.') and not re.search(mask,d,re.I)]
        if 'flight_records_all.json' in fs and 'manifest.json' in fs:yield Path(p)
def run():
 lift,e,a,g=load_lift()
 acct=accountset(e.account)
 aa=accountset(a.account);ra=set(a.record_id)-{''};auth=lift|ra
 print('core',len(lift),len(acct),len(aa),len(ra),len(auth),len(lift-ra),len(ra-lift),len(lift&g),flush=True)
 base_lift=lift;lift=auth
 ai=a[a.record_id.isin(lift)]
 out=dict(timestamp_utc=strftime('%Y-%m-%dT%H:%M:%SZ',gmtime()),authority=len(lift),operation_lift=len(ra),all_operation_holders=len(acct),lifting_operation_holders=len(aa),all_operation_ids=e.record_id.nunique(),authority_operation_agree=len(base_lift&ra),authority_only=len(base_lift-ra),operation_only=len(ra-base_lift),source_A=len(base_lift),authority_KML_index=len(lift&g),authority_holders=ai.account.nunique(),authority_multiple_holders=int((ai.groupby('record_id').account.nunique()>1).sum()))
 d=collections.defaultdict(set);cx=collections.Counter();pairs=collections.defaultdict(set);labels=collections.Counter();signs=collections.Counter()
 for p in dji_lists():
    cx['list_files']+=1
    try:
        man=json.loads((p/'manifest.json').read_text());acc=norm(man.get('account'))
        if not acc:cx['missing_owner']+=1;continue
        x=json.loads((p/'flight_records_all.json').read_text())
        if not man.get('complete') or len(x)!=man['total_count']:cx['incomplete']+=1;continue
        cx['complete']+=1
        d['accounts'].add(acc)
        cx['raw_rows']+=len(x)
        for row in x:
            r=canon(row.get('serial_number'))
            if not r:cx['non_standard']+=1;continue
            d['all_r'].add(r)
            mode=row.get('usage_type')
            if isinstance(mode,int) and mode<50:labels[(mode,r in lift)] += 1
            if mode==2:d['usage2_r'].add(r);d['usage2_owners'].add(acc)
            if r in lift:
                d['linked_owners'].add(acc)
                d['linked_r'].add(r)
                if row.get('id') is not None:
                    pairs[r].add(acc)
                    d['linked_id_r'].add(r)
                    d['linked_id_owners'].add(acc)
        del x
    except Exception as e0:
        cx['error_'+type(e0).__name__]+=1
 out['usage2_outside_authority']=len(d['usage2_r']-lift)
 out['operation_usage_2_conflict']=len(d['linked_r']-d['usage2_r'])
 out['saved_lists']={**cx,**{k:len(v) for k,v in d.items()},'authority_unmatched':len(lift-d['linked_id_r']),'multi_owner_mapped':sum(len(a)>1 for a in pairs.values()),'owner_union':len(acct|d['accounts']),'owner_overlap':len(acct&d['accounts']),'lift_owner_overlap':len(aa&d['linked_owners'])}
 study=Path('..')
 vv=pd.read_parquet('/data/bamboo_mujoco_sim/inputs/zhushan_v2/02_竹山架次.parquet',columns=['record_id','sample_bamboo_main','model'])
 vmain=set(vv.loc[vv.sample_bamboo_main,'record_id']);v=set(vv.record_id)
 out['main_by_model_mapped']={m:int(((vv.model==m)&vv.sample_bamboo_main&vv.record_id.isin(d['linked_id_r'])).sum()) for m in ['T100','T100S','FC200']}
 out['bamboo_v2']=dict(all_r=len(v),all_authority=len(v&lift),main_r=len(vmain),main_authority=len(vmain&lift),main_linked=len(vmain&d['linked_id_r']),main_by_model={m:int(((vv.model==m)&vv.sample_bamboo_main).sum()) for m in ['T100','T100S','FC200']})
 x=pd.read_csv(study/'matched.csv',usecols=['record_id','serial_number','id'])
 current=set(x.serial_number.map(canon))-{''};dji=d['linked_id_r'];union=dji|current
 sample=pd.read_csv(study/'sample.csv',usecols=['code','serial_number'])
 out['logstudy']={'main_authority_unmatched':len(vmain-lift),'all':len(current),'authority':len(lift&current),'mapped_union':len(union&lift),'authority_without_mapped_id':len(lift-union)}
 for name,key in [('sample','sample'),('quality','quality'),('align/queue','queue'),('align/metrics','metrics'),('diagnosis','diagnosis')]:
    src=pd.read_csv(study/(name+'.csv'),usecols=['code'])
    s=set(sample[sample.code.isin(src.code)].serial_number.map(canon))-{''}
    out['logstudy'][key]=dict(n=len(s),authority=len(s&lift),main=len(s&vmain))
    if key=='quality':
        out['logstudy'].update(authority_pending=len(lift-s),mapped_pending=len(lift&union-s),main_pending=len(vmain-s),main_mapped_pending=len(vmain&union-s))
 print(json.dumps(out,indent=2))
 Path('summary.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
 try:run()
 except Exception as e:print('error',type(e).__name__);sys.exit(1)
