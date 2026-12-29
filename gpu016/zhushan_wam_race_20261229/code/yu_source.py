"""E68-approved pilot trajectory, 10 Hz. Keep identifiers and records on the server.
See yu_source/README_说明.md; --prepare streams a restricted QC index to stdin of
the server job. Neither mode reads or writes raw trajectories across hosts.
"""
import argparse, hashlib, io, json, os, sys
from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow.parquet as pq

SOURCE_SHA = "ab03b299163770e3443b823dd005687441f5343306a55e761e76e6c777c8f89c"
START_SHA = "f74bada26321fd7a24171f07ac34d9f0f1da202148030942a55ec9e2d5c226ea"
BASE = Path("/data/dji_agras_db_20261219")
OUT = Path("work_yu")
TRAJ = "rid t_s local_x_m local_y_m rel_h_m vxy vup load_kg soc_pct".split()
KEYS = "rid drone_type work_date n_frames".split()
QC = "start_ts_ms duration_s median_dt_ms dt_gap_cnt n_load_laps loaded_kg_median gps_cross_qc_pass rtk_fix_frac gps_jump_cnt j_laps".split()


def check(condition, label):
    if not condition:
        raise ValueError(label)


def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as stream:
        for b in iter(lambda: stream.read(2**20), b''):
            h.update(b)
    return h.hexdigest()


def prepare(summary, start):
    check(digest(start)==START_SHA, 'Unexpected start table')
    data = pd.read_parquet(summary, columns=KEYS+QC+['op_bucket','owner','j_nickname'])
    check(data.owner.nunique(dropna=False)==data.j_nickname.nunique(dropna=False)==1 and
          data.owner.notna().all() and data.j_nickname.notna().all(), 'Ambiguous account')
    check(data.op_bucket.eq('lift').all() and data.drone_type.eq('T100S').all(), 'Wrong population')
    keep = data[KEYS+QC].merge(pd.read_csv(start), on=['rid','start_ts_ms'], validate='1:1')
    check(len(keep)==len(data)==keep.rid.nunique()==658, 'Unexpected join')
    keep.to_csv(sys.stdout, index=False)


def save(df, dest):
    tmp = dest.with_suffix('.part')
    df.to_parquet(tmp, index=False, compression='zstd')
    check(pq.ParquetFile(tmp).metadata.num_rows==len(df), 'Write failed')
    os.replace(tmp, dest)


def run():
    os.umask(0o077)
    OUT.mkdir(mode=0o700,exist_ok=True)
    src = BASE/'downward_radar_agl'/'pilot_A0068_2026_lift_10hz_native_f12_f14.parquet'
    idx = src.parent/'pilot_A0068_2026_lift_radar_index.parquet'
    check(digest(src)==SOURCE_SHA, 'Source differs from E68')
    supplied = sys.stdin.buffer.read() if not sys.stdin.isatty() else b''
    raw_qc = OUT/'qc_input.csv'
    meta = pd.read_csv(io.BytesIO(supplied) if supplied else raw_qc)
    check(list(meta.columns)==KEYS+QC and len(meta)==meta.rid.nunique()==658,'QC fields')
    f = pd.read_parquet(src,columns=TRAJ+['pilot_id','work_date'])
    check(len(f)==2430373 and f.pilot_id.eq('A0068').all(), 'Frame source')
    i = pd.read_parquet(idx,columns=KEYS+['pilot_id'])
    check(i.pilot_id.eq('A0068').all() and i.drone_type.eq('T100S').all(),'Pilot source')
    i = i.merge(meta,on=KEYS,validate='1:1').merge(
        f.groupby(['rid','work_date'],sort=False).size().rename('n_frames').reset_index(),
        on=['rid','work_date','n_frames'],validate='1:1')
    check(len(i)==658 and i.n_frames.sum()==len(f), 'ID, date, model or count mismatch')
    bj = pd.to_datetime(i.start_ts_ms,unit='ms',utc=True).dt.tz_convert('Asia/Shanghai')
    check(bj.dt.strftime('%Y-%m-%d').eq(i.work_date).all(),'Timestamp mismatch')
    check(f.rid.ne(f.rid.shift()).sum()==658 and (f.groupby('rid',sort=False).t_s.diff().dropna()>0).all(),'Ordering')
    check(f.groupby('rid',sort=False).t_s.min().eq(0).all(), 'Clock offset')
    n = pd.read_parquet(BASE/'tables'/'flights_index.parquet',columns=['rid','owner_hash','start_ts_ms','n_frames'])
    overlap = int(n.rid.isin(i.rid).sum())
    check(not overlap and not n.owner_hash.eq('A0068').any(), 'Disambiguate repeated pilot key or rid')
    # A0068 is a separate reporting namespace, not a decoded national owner hash.
    i['owner_hash'] = 'A0068'
    i['eligible'] = (i.duration_s>60)&(i.n_load_laps>0)&(i.loaded_kg_median<=140)
    out = dict(source_sha256=SOURCE_SHA,index_sha256=digest(idx),times_sha256=START_SHA,
               flights=len(i),frames=len(f),days=i.work_date.nunique(),national_rid_overlap=overlap,
               same_clock_and_frames=len(i.merge(n,on=['start_ts_ms','n_frames'])),
               eligible=int(i.eligible.sum()),eligible_gps=int((i.eligible&i.gps_cross_qc_pass).sum()),
               gps=int(i.gps_cross_qc_pass.sum()),missing=f[TRAJ].isna().sum().to_dict())
    v=f.groupby('rid',sort=False)[['local_x_m','local_y_m','rel_h_m','t_s']].diff(10)
    out['vup_dh_corr']=float((v.rel_h_m/v.t_s).corr(f.vup))
    out['vxy_dxy_corr']=float((np.hypot(v.local_x_m,v.local_y_m)/v.t_s).corr(f.vxy))
    if supplied:
        raw_qc.write_bytes(supplied)
    save(i[['rid','drone_type','work_date','start_ts_ms','owner_hash']],OUT/'index.parquet')
    save(i[KEYS+QC+['eligible']],OUT/'qc.parquet')
    save(f[TRAJ],OUT/'frames.parquet')
    (OUT/'receipt.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prepare',nargs=2,type=Path,metavar=('SUMMARY','START_CSV'))
    args=p.parse_args()
    if args.prepare:
        prepare(*args.prepare)
    else:
        run()
