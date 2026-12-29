from discover import *
import sqlite3,json,pyarrow.parquet as pq
def inspect():
 checked=set()
 for gi,rt,p,c in search():
    try:
      if gi<7 and c in ['lifting','playback','parquet','db','sqlite']:
        if c=='parquet' or p.suffix=='.parquet':
            col=tuple(pq.ParquetFile(p).schema.names)
            if (gi,col) in checked: continue
            checked.add((gi,col))
            print('schema',gi,pq.ParquetFile(p).metadata.num_rows,[i for i in col if re.search(r'^r$|serial|record|^id|_id$|model|type|lifting|bamboo|操|吊运|架次|采集|编号',i,re.I)][:40])
        elif c in ['db','sqlite']:
            con=sqlite3.connect(f'file:{p}?mode=ro',uri=True)
            tlist=[i[0] for i in con.execute("select name from sqlite_master where type='table'") if re.fullmatch('[a-zA-Z_]+',i[0])]
            for table in tlist[:15]:
                print('table',gi,table,'col',[i[1] for i in con.execute(f'pragma table_info("{table}")') if re.search(r'^r$|serial|record|^id|_id$|model|type|lifting|bamboo|操|吊运|架次|采集|编号',i[1],re.I)][:40])
        else:print('file',gi,c,p.suffix,p.stat().st_size)
      if gi>=7 and c in ['raw_list','manifest']:
         if c=='manifest' and p.suffix!='.json':continue
         sig=(gi,c,tuple(re.sub(r'[^a-z_]','',p.name.lower())[:30] for _ in [0]))
         if sig in checked:continue
         checked.add(sig)
         x=json.loads(p.read_text())
         if isinstance(x,list) and x:x=x[0]
         if not isinstance(x,dict):continue
         print('schema',gi,c,'fields',[k for k in x if re.fullmatch('[a-zA-Z_]+',k) and not re.search('token|secret|pass|auth|cred',k,re.I)][:72])
    except Exception as e:
        print('missing',gi,type(e).__name__)
if __name__=='__main__':inspect()
