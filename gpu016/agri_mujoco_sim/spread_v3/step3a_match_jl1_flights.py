#!/usr/bin/env python3
"""Step 3A: Intersect all 10Hz spreading flights (with auto/manual mode labels)
against the 5,295 JL1 z18 mix_pseudo/step1500 prediction blocks + RGB tiles.
"""
import os, json, math, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

os.environ['OMP_NUM_THREADS'] = '1'
DB = Path('/data/dji_agras_db_20261219/tables')
JL1 = Path('/data/jl1_nanping_jiangxi_spreading_z18_20261022')
V2_TAG = Path('/data/agri_mujoco_sim/spread_v2_1228/mode_audit/tagged.parquet')
OUT = Path('/data/agri_mujoco_sim/spread_v3/out')
N_WORKERS = int(os.getenv('N_WORKERS', '32'))

# Build tile -> block_id lookup
blocks = json.loads((JL1 / 'blocks.json').read_text())
TILE_TO_BLOCK = {}
for b in blocks:
    bid = b['id']
    for tx, ty in b['coords']:
        TILE_TO_BLOCK[(tx, ty)] = bid

def latlon_to_z18_vec(lat, lon):
    n = 1 << 18
    tx = np.floor((lon + 180.0) / 360.0 * n).astype(np.int32)
    lat_r = np.deg2rad(np.clip(lat, -85.0, 85.0))
    ty = np.floor((1.0 - np.arcsinh(np.tan(lat_r)) / math.pi) / 2.0 * n).astype(np.int32)
    return tx, ty

def scan_shard(args):
    shard_rel, meta_dict = args
    cols = ['rid', 'lat', 'lon', 'spread_on', 'vxy', 'radar_alt_m', 'spread_rate', 'spread_valve', 'disc_rpm', 'hopper_g']
    df = pq.read_table(DB / shard_rel, columns=cols, use_threads=False).to_pandas()
    matched = []
    for rid, g in df.groupby('rid', sort=False):
        if rid not in meta_dict:
            continue
        m = meta_dict[rid]
        lat = g['lat'].to_numpy(float)
        lon = g['lon'].to_numpy(float)
        ok = np.isfinite(lat) & np.isfinite(lon) & (lat > 18) & (lat < 54) & (lon > 73) & (lon < 135)
        if ok.sum() < 100:
            continue
        # Subsample every 5th frame for fast exact block hit rate
        tx, ty = latlon_to_z18_vec(lat[ok][::5], lon[ok][::5])
        hits = {}
        n_hit = 0
        for x, y in zip(tx.tolist(), ty.tolist()):
            bid = TILE_TO_BLOCK.get((x, y))
            if bid is not None:
                n_hit += 1
                hits[bid] = hits.get(bid, 0) + 1
        cov = n_hit / len(tx)
        if cov < 0.5:
            continue
        main_block = max(hits.items(), key=lambda kv: kv[1])[0]
        on = (g['spread_on'].to_numpy(float) == 1.0)
        matched.append({
            'rid': rid, 'fid': m['fid'], 'account': m['account'], 'fold': m['fold'],
            'drone_type': m['drone_type'], 'mode_grp': m['mode_grp'], 'work_date': m['work_date'],
            'parquet_shard': shard_rel, 'prov': m['prov'], 'city': m['city'],
            'block_id': main_block, 'n_blocks': len(hits), 'jl1_cov': cov,
            'lat_med': float(np.median(lat[ok])), 'lon_med': float(np.median(lon[ok])),
            'n_frames': len(g), 'n_on': int(on.sum()),
            'med_vxy': float(np.nanmedian(g['vxy'].to_numpy(float)[on])) if on.any() else np.nan,
            'med_h': float(np.nanmedian(g['radar_alt_m'].to_numpy(float)[on])) if on.any() else np.nan,
            'med_disc': float(np.nanmedian(g['spread_rate'].to_numpy(float)[on])) if on.any() else np.nan,
            'med_auger': float(np.nanmedian(g['spread_valve'].to_numpy(float)[on])) if on.any() else np.nan,
        })
    return matched

if __name__ == '__main__':
    idx = pd.read_parquet(DB / 'flights_index.parquet', filters=[('op_bucket', '=', 'spread')])
    idx = idx[idx['gps_cross_qc_pass']].copy()
    idx['fid'] = idx['rid'].map(lambda x: hashlib.sha256(str(x).encode()).hexdigest()[:16])
    idx['account'] = idx['owner_hash'].map(lambda x: hashlib.sha256(str(x).encode()).hexdigest()[:12])
    idx['fold'] = idx['account'].map(lambda s: int(s, 16) % 5)
    tag = pd.read_parquet(V2_TAG)[['fid', '分组', 'distance', 'device']].copy()
    tag['mode_grp'] = tag['分组'].map({'自动': 'auto', '手动': 'manual', '混合': 'mixed'}).fillna('other')
    m = idx.merge(tag[['fid', 'mode_grp', 'distance', 'device']], on='fid', how='left')
    m['mode_grp'] = m['mode_grp'].fillna('unknown')

    tasks = []
    for shard, grp in m.groupby('parquet_shard'):
        md = {r.rid: {'fid': r.fid, 'account': r.account, 'fold': int(r.fold),
                      'drone_type': r.drone_type, 'mode_grp': r.mode_grp,
                      'work_date': str(r.work_date), 'prov': str(r.prov), 'city': str(r.city)}
              for r in grp.itertuples()}
        tasks.append((shard, md))

    all_m = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for res in ex.map(scan_shard, tasks):
            all_m.extend(res)

    mdf = pd.DataFrame(all_m)
    mdf = mdf.merge(tag[['fid', 'distance', 'device']], on='fid', how='left')
    mdf.to_parquet(OUT / 'jl1_matched_spread_flights.parquet', index=False)
    print(f'Total 10Hz spread flights inside JL1 z18 mix_pseudo/step1500 blocks (cov>=0.5): {len(mdf)}')
    print('Unique accounts:', mdf['account'].nunique(), 'Unique devices:', mdf['device'].nunique(), 'Unique blocks:', mdf['block_id'].nunique())
    print('\nBreakdown by Airframe x Mode:')
    print(mdf.groupby(['drone_type', 'mode_grp']).size().unstack(fill_value=0))
    print('\nBreakdown by Province x Mode:')
    print(mdf.groupby(['prov', 'mode_grp']).size().unstack(fill_value=0))
