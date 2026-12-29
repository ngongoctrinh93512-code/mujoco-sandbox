from spatial import *
import duckdb
def key(s):return hashlib.sha256(s.encode()).hexdigest()[:16]
def link():
    a=pd.concat([pd.read_parquet(db/'flights_index.parquet',filters=[('op_bucket','=','spread')],columns=['rid','drone_type','start_ts_ms','n_frames','gps_cross_qc_pass']) for db in SOURCES])
    a['day']=((a.start_ts_ms/1000+8*3600)//86400).astype(int)
    a['fid']=a.rid.map(key)
    a['time']=a.start_ts_ms
    con=duckdb.connect();con.execute('set threads=10')
    dev=con.sql(f"""select record_id rid, upper(device_raw) sn,operation_type_raw typ from '{PANEL}' where record_id in (select rid from a)""").df()
    assert dev.sn.str.fullmatch('[0-9A-Z]{14}').all() and dev.typ.eq('播撒').all()
    a=a.merge(dev[['rid','sn']],on='rid',how='left',validate='1:1')
    a['device']=a.sn.map(key,na_action='ignore')
    if Path('out/more_ids.csv').exists():
        extra=pd.read_csv('out/more_ids.csv',dtype=str).drop_duplicates()
        a=a.merge(extra.rename(columns={'device':'extra'}),on='fid',how='left',validate='1:1')
        mismatch=a.device.notna()&a.extra.notna()&(a.device!=a.extra)
        print('conflict',mismatch.sum())
        a['device']=a.device.fillna(a.extra).mask(mismatch)
    j=pd.concat([pd.read_parquet(p) for p in Path('cache').glob('join*.parquet')])
    a=a.merge(j,on='rid',validate='1:1')
    assert len(a)==82853 and a.fid.is_unique
    a['mapped']=a.valid_active>0
    a['map90']=(a.active>0)&(a.valid_active>=.9*a.active)
    a['identified']=a.device.notna()
    a['keep']=a.mapped&a.gps_cross_qc_pass
    print(a.groupby(['identified','mapped'])[['fid','device','map90','keep']].agg(dict(fid='size',device='nunique',map90='sum',keep='sum')))
    print(a[a.mapped].groupby('drone_type').agg({'device':'nunique','fid':'size'}))
    a.drop(columns=['sn','time','start_ts_ms','rid']).to_parquet('out/map_audit.parquet',index=False)
    a[a.mapped].groupby(['identified','drone_type']).agg({'device':'nunique','fid':'size','valid_active':'sum','map90':'sum','keep':'sum'}).to_csv('out/map_counts.csv')
    meta=a[['rid','device','day','time','fid','keep','map90']]
    con.execute("""copy (select t.* exclude(rid), m.* exclude(rid,keep) from 'cache/decisions*.parquet' t join meta m using (rid)
               where keep and here0>=0 and ahead0>=0 and far0>=0 and v<=20 and isfinite(turn)) to 'cache/irl.parquet' (format parquet)""")
    print(con.sql("select count(*), count(distinct device),count(distinct fid),count(*) filter(device is null) from 'cache/irl.parquet'").fetchall())
if __name__=='__main__':link()
