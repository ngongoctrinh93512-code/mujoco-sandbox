"""Internal join to the de-identified release. Sends only study linkage keys to gpu016."""
import sys,gzip,io,os
from pathlib import Path
import pandas as pd
os.umask(0o077)
if __name__=='__main__':
    if sys.argv[1:] == ['--prepare']:
        src=Path('../吊运标准底库_20261125/releases/v2.1_unified_planet_rgb_20261128/data/01_全量吊运架次.parquet')
        fields=['record_id','account_fe','pilot_fe','aircraft_fe','bamboo_far_share']
        f=pd.read_parquet(src,columns=fields)
        assert f.record_id.is_unique and len(f)==283501
        for c in fields[1:4]:
            assert f[c].dropna().mod(1).eq(0).all()
            f[c]=f[c].astype('Int64')
        sys.stdout.buffer.write(gzip.compress(f.to_csv(index=False).encode(),compresslevel=3,mtime=0))
    else:
        f=pd.read_csv(io.BytesIO(gzip.decompress(sys.stdin.buffer.read()))).rename(columns={'record_id':'rid'})
        assert f.rid.is_unique and len(f)==283501
        y=pd.read_parquet('work_yu/index.parquet')[['rid']].merge(f,validate='1:1')
        assert len(y)==457
        ys=None
        for c in ['account_fe','pilot_fe','aircraft_fe']:
            assert y[c].nunique()==1 and y[c].min()>=0
            q=set(f.loc[f[c].isin(y[c]),'rid'])
            assert len(q)==527 and (ys is None or q==ys)
            ys=q
        n=pd.read_parquet('/data/dji_agras_db_20261219/tables/flights_index.parquet',columns=['rid','owner_hash','in_v2_lift_base','drone_type','duration_s','n_load_laps','loaded_kg_median'])
        q=n[n.rid.isin(ys)]
        Path('work_yu/exclude.txt').write_text(''.join(x+'\n' for x in sorted(q.owner_hash.unique())))
        print('A0068 frozen rows, linked 10 Hz, national overlap',len(ys),len(y),len(q))
        n=n[n.in_v2_lift_base.eq(True)&(n.duration_s>60)&n.drone_type.isin(['T100','T100S'])&(n.n_load_laps>0)&(n.loaded_kg_median<=140)]
        assert len(n)==56645
        a=n.merge(f,on='rid',validate='1:1',how='left')
        for b in [a,a[a.drone_type.eq('T100S')],a[a.owner_hash.eq('details')]]:
            print('rows, nulls, owners, accounts, pilot FE, aircraft FE',len(b),b.account_fe.isna().sum(),b.owner_hash.nunique(),b.account_fe.nunique(),b.pilot_fe.nunique(),b.aircraft_fe.nunique())
        keep=f[f.rid.isin(n.rid)|f.rid.isin(ys)]
        keep.to_parquet('work_yu/release_keys.parquet',index=False)
        a[['rid','account_fe','pilot_fe','aircraft_fe']].to_parquet('work_yu/frozen.parquet',index=False)
