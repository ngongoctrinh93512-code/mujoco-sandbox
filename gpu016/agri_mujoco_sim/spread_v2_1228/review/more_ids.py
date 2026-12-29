"""Only resolve unique physical 14-character body IDs via exact flight keys.
Run on the Mac with access to gpu016-pub. STDOUT contains hashed extra links only.
"""
import sys, subprocess, csv, hashlib, re
from pathlib import Path
import duckdb
from collections import defaultdict
EXTRACT=r'''
import hashlib, re, sys, glob, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
def sha(x):
    return hashlib.sha256(x.encode('utf-8')).hexdigest()[:16]
def read_one(path):
    with zipfile.ZipFile(path) as z:
        s=z.read('xl/worksheets/sheet1.xml').decode('utf-8')
    header=s.split('</row>',1)[0]
    cols=dict((n,c) for c,n in re.findall(r'<c r="([A-Z]+)1"[^>]*><is><t>([^<>]+)</t>',header))
    if not all(k in cols for k in ('飞行记录编号','机身码','作业方式')):
        return None
    def val(key):
        return dict(re.findall('<c r="'+cols[key]+r'(\d+)"[^>]*><is><t>([^<>]+)</t>',s))
    types=val('作业方式')
    if '播撒' not in types.values():return []
    rid=val('飞行记录编号'); sn=val('机身码')
    out=[]
    for i,t in types.items():
        if t!='播撒':continue
        r=rid.get(i,'').strip(); b=sn.get(i,'').strip().upper()
        if re.fullmatch('[A-Z0-9]{14}',b) and r.startswith('R'):
            out.append((sha(r),sha(b)))
    return out
def gather(files):
    count=0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for records in pool.map(read_one,files):
            if records is None: count+=1
            else: yield from records
    print(f'Excel files={len(files)}, unsupported={count}',file=sys.stderr,flush=True)
'''
exec(EXTRACT)
remote=r'''
files=[]
for p in ('dji_incremental_20261024/outputs','dji_five_20261121','dji_huang_20261121','dji_zhang_20261208','zh_dji_121_17pilots'):
    files.extend(glob.glob('/data/'+p+'/**/飞行记录/*.xlsx',recursive=True))
for a,b in gather(files): print(a,b)
'''
def main():
    base=Path(__file__).resolve().parents[2]/'统一轨迹面板_20261001'
    server=None
    if '--local-only' not in sys.argv:
        server=subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','gpu016-pub','python3 -B -'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        server.stdin.write(EXTRACT+remote);server.stdin.close()
    c=duckdb.connect()
    c.execute('set threads=4')
    paths=[str(next(base.glob(p+'/parquet_10hz/flights_index.parquet'))) for p in ('16服务器回传_20261219*','余晓韦全量10Hz补采*')]
    c.execute("create temp table f as select rid from read_parquet(?) where op_bucket='spread'",[paths])
    ref={sha(r):sha(v.upper().strip()) if v else '' for r,v in c.execute('select f.rid,device_raw from f left join read_parquet(?) p on p.record_id=f.rid',[str(base/'01_统一主库/flight_panel.parquet')]).fetchall()}
    seen=defaultdict(set)
    def add(tag,records):
        n=len(seen); counts=0; bad=0
        for a,b in records:
            if a not in ref:continue
            if ref[a]:
                counts+=1; bad+=ref[a]!=b
            else:seen[a].add(b)
        print(tag,'new',len(seen)-n,'overlap',counts,'disagree',bad,file=sys.stderr,flush=True)
    extras=list(base.glob('*批次_20261024/01_统一主库/flight_panel.parquet'))
    q=c.execute("select record_id,upper(trim(device_raw)) from read_parquet(?,union_by_name=true) where operation_type_raw='播撒' and regexp_full_match(trim(device_raw),'[0-9A-Za-z]{14}')",[list(map(str,extras))]).fetchall()
    add('supplemental panels',((sha(a),sha(b)) for a,b in q))
    files=list(base.glob('15服务器回传*/数据/**/飞行记录/*.xlsx'))+list(base.glob('16服务器回传_20261208*/**/飞行记录/*.xlsx'))+list(base.glob('四川吊运/**/飞行记录/*.xlsx'))
    add('local Excel', gather(files))
    if server is not None:
        add('server Excel',(line.split() for line in server.stdout if line.strip()))
        if server.wait()!=0:raise RuntimeError('SSH failed; pass --local-only for a partial run')
    print('nonunique excluded',sum(len(v)!=1 for v in seen.values()),file=sys.stderr,flush=True)
    w=csv.writer(sys.stdout,lineterminator='\n');w.writerow(['fid','device'])
    for f,s in sorted(seen.items()):
        if len(s)==1:w.writerow([f,next(iter(s))])
if __name__=='__main__':main()
