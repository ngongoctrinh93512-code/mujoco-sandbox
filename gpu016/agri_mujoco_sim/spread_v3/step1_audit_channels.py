#!/usr/bin/env python3
"""Step 1A: Comprehensive 10Hz Actuator, Hopper Mass, Swath & Battery Audit
across Airframes (T100S, T70P, T60) x Modes (auto, manual).
Uncovers exact physical relationships before fitting V3 mechanics.
"""
import os, json, hashlib, math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

DB = Path('/data/dji_agras_db_20261219/tables')
V2_TAG = Path('/data/agri_mujoco_sim/spread_v2_1228/mode_audit/tagged.parquet')
OUT = Path('/data/agri_mujoco_sim/spread_v3/out')
OUT.mkdir(parents=True, exist_ok=True)
N_WORKERS = int(os.getenv('N_WORKERS', '32'))

def fid_of(rid):
    return hashlib.sha256(str(rid).encode()).hexdigest()[:16]

def acc_of(owner_hash):
    return hashlib.sha256(str(owner_hash).encode()).hexdigest()[:12]

def process_shard(args):
    shard_rel, meta_dict = args
    cols = ['rid', 't_s', 'local_x_m', 'local_y_m', 'rel_h_m', 'radar_alt_m',
            'vx', 'vy', 'vxy', 'vup', 'mode', 'soc_pct', 'swath_m',
            'spread_on', 'spread_rate', 'disc_rpm', 'spread_valve', 'hopper_g']
    df = pq.read_table(DB / shard_rel, columns=cols, use_threads=False).to_pandas()
    rows = []
    trans_rows = []
    for rid, g in df.groupby('rid', sort=False):
        if rid not in meta_dict:
            continue
        m = meta_dict[rid]
        t = g['t_s'].to_numpy(float)
        n = len(t)
        if n < 250:
            continue
        dt = np.diff(t, prepend=t[0])
        if not np.all((dt[1:] > 0.085) & (dt[1:] < 0.115)):
            continue
        dt[0] = 0.1

        on = (g['spread_on'].to_numpy(float) == 1.0)
        n_on = int(on.sum())
        if n_on < 50:
            continue

        # Channels:
        # spread_rate = centrifugal disc RPM
        # spread_valve = auger/feeder RPM (or valve opening proxy)
        # disc_rpm = DJI internal flow rate proxy (g/s)
        # hopper_g = load cell weight (g)
        disc_rpm = g['spread_rate'].to_numpy(float)
        auger = g['spread_valve'].to_numpy(float)
        flow_gs = g['disc_rpm'].to_numpy(float)
        hop_kg = g['hopper_g'].to_numpy(float) * 0.001
        vxy = g['vxy'].to_numpy(float)
        vup = g['vup'].to_numpy(float)
        rad_h = g['radar_alt_m'].to_numpy(float)
        swath = g['swath_m'].to_numpy(float)
        soc = g['soc_pct'].to_numpy(float)

        # Clean start/end hopper mass (when gate off near start/end)
        off_head = np.where(~on[:40])[0]
        off_tail = np.where(~on[-40:])[0] + (n - 40)
        h_start = np.nanmedian(hop_kg[off_head[:15]]) if len(off_head) >= 5 else np.nan
        h_end = np.nanmedian(hop_kg[off_tail[-15:]]) if len(off_tail) >= 5 else np.nan
        dm_hopper = h_start - h_end if (np.isfinite(h_start) and np.isfinite(h_end)) else np.nan

        # Integrated proxies (in kg or rpm*s)
        flow_kg_int = float(np.nansum(np.clip(flow_gs, 0, 20000) * 0.001 * dt))
        flow_on_int = float(np.nansum(np.clip(flow_gs[on], 0, 20000) * 0.001 * dt[on]))
        auger_int = float(np.nansum(np.clip(auger, 0, 2000) * dt))
        auger_on_int = float(np.nansum(np.clip(auger[on], 0, 2000) * dt[on]))

        # Within-flight instantaneous relationship between flow_gs and auger (when on & steady)
        valid_qa = on & np.isfinite(flow_gs) & np.isfinite(auger) & (auger > 5) & (flow_gs > 10)
        if valid_qa.sum() >= 30:
            ratio_fa = flow_gs[valid_qa] * 0.001 / auger[valid_qa]  # kg/s per auger_unit
            k_fa_med = float(np.median(ratio_fa))
            k_fa_cv = float(np.std(ratio_fa) / max(np.mean(ratio_fa), 1e-6))
            corr_fa = float(np.corrcoef(auger[valid_qa], flow_gs[valid_qa])[0, 1]) if np.std(auger[valid_qa]) > 1e-3 and np.std(flow_gs[valid_qa]) > 1e-3 else np.nan
            # Also check flow vs vxy * swath (speed-proportional control in auto vs manual!)
            valid_v = valid_qa & np.isfinite(vxy) & (vxy > 1.0)
            corr_fv = float(np.corrcoef(vxy[valid_v], flow_gs[valid_v])[0, 1]) if valid_v.sum() >= 30 and np.std(vxy[valid_v]) > 0.2 and np.std(flow_gs[valid_v]) > 5 else np.nan
            corr_av = float(np.corrcoef(vxy[valid_v], auger[valid_v])[0, 1]) if valid_v.sum() >= 30 and np.std(vxy[valid_v]) > 0.2 and np.std(auger[valid_v]) > 1 else np.nan
        else:
            k_fa_med = k_fa_cv = corr_fa = corr_fv = corr_av = np.nan

        # True mass rate per auger unit from hopper delta
        k_hopper_auger = dm_hopper / auger_on_int if (np.isfinite(dm_hopper) and dm_hopper > 3 and auger_on_int > 50) else np.nan
        k_hopper_flow = dm_hopper / flow_on_int if (np.isfinite(dm_hopper) and dm_hopper > 3 and flow_on_int > 3) else np.nan

        # Battery / SOC
        valid_soc = np.isfinite(soc) & (soc > 0) & (soc <= 100)
        soc_start = float(soc[valid_soc][0]) if valid_soc.sum() > 20 else np.nan
        soc_end = float(soc[valid_soc][-1]) if valid_soc.sum() > 20 else np.nan
        dsoc = soc_start - soc_end if (np.isfinite(soc_start) and np.isfinite(soc_end)) else np.nan

        rows.append({
            'rid': rid, 'fid': m['fid'], 'account': m['account'], 'fold': m['fold'],
            'drone_type': m['drone_type'], 'mode_grp': m['mode_grp'], 'work_date': m['work_date'],
            'dur_s': float(t[-1] - t[0]), 'on_s': float(n_on * 0.1),
            'h_start_kg': h_start, 'h_end_kg': h_end, 'dm_hopper_kg': dm_hopper,
            'flow_on_kg': flow_on_int, 'flow_all_kg': flow_kg_int,
            'auger_on_int': auger_on_int, 'auger_all_int': auger_int,
            'k_hopper_auger': k_hopper_auger, 'k_hopper_flow': k_hopper_flow,
            'k_fa_med': k_fa_med, 'k_fa_cv': k_fa_cv,
            'corr_fa': corr_fa, 'corr_fv': corr_fv, 'corr_av': corr_av,
            'med_disc_rpm': float(np.nanmedian(disc_rpm[on])) if np.isfinite(disc_rpm[on]).any() else np.nan,
            'med_auger': float(np.nanmedian(auger[on])) if np.isfinite(auger[on]).any() else np.nan,
            'med_flow_kgs': float(np.nanmedian(flow_gs[on]) * 0.001) if np.isfinite(flow_gs[on]).any() else np.nan,
            'med_vxy': float(np.nanmedian(vxy[on])) if np.isfinite(vxy[on]).any() else np.nan,
            'med_radar_h': float(np.nanmedian(rad_h[on])) if np.isfinite(rad_h[on]).any() else np.nan,
            'med_swath': float(np.nanmedian(swath[on])) if np.isfinite(swath[on]).any() else np.nan,
            'soc_start': soc_start, 'soc_end': soc_end, 'dsoc_pct': dsoc,
            'pass_dist_m': m['pass_dist_m'], 'n_pairs': m['n_pairs'],
        })

        # Sample clean gate rise/fall transients for electromechanical time constants (max 4 per flight)
        if np.isfinite(dm_hopper) and 5 <= dm_hopper <= 120:
            flips = np.flatnonzero(np.diff(on.astype(np.int8)) != 0) + 1
            cnt = 0
            for idx in flips:
                if cnt >= 4 or idx < 20 or idx + 25 >= n:
                    continue
                is_rise = bool(on[idx])
                if is_rise:
                    if on[idx-15:idx].any() or (~on[idx:idx+25]).any():
                        continue
                    plat_f = np.nanmedian(flow_gs[idx+15:idx+25])
                    plat_a = np.nanmedian(auger[idx+15:idx+25])
                    plat_d = np.nanmedian(disc_rpm[idx+15:idx+25])
                    if not (np.isfinite(plat_f) and plat_f > 200 and np.isfinite(plat_a) and plat_a > 10):
                        continue
                    f_win = flow_gs[idx-5:idx+25] / plat_f
                    a_win = auger[idx-5:idx+25] / plat_a
                    d_win = disc_rpm[idx-5:idx+25] / max(plat_d, 100.0) if np.isfinite(plat_d) and plat_d > 100 else np.full(30, np.nan)
                else:
                    if (~on[idx-20:idx]).any() or on[idx:idx+15].any():
                        continue
                    plat_f = np.nanmedian(flow_gs[idx-10:idx-2])
                    plat_a = np.nanmedian(auger[idx-10:idx-2])
                    plat_d = np.nanmedian(disc_rpm[idx-10:idx-2])
                    if not (np.isfinite(plat_f) and plat_f > 200 and np.isfinite(plat_a) and plat_a > 10):
                        continue
                    f_win = flow_gs[idx-5:idx+25] / plat_f
                    a_win = auger[idx-5:idx+25] / plat_a
                    d_win = disc_rpm[idx-5:idx+25] / max(plat_d, 100.0) if np.isfinite(plat_d) and plat_d > 100 else np.full(30, np.nan)
                if np.isfinite(f_win).all() and np.isfinite(a_win).all():
                    rec = {'drone_type': m['drone_type'], 'mode_grp': m['mode_grp'], 'edge': 'rise' if is_rise else 'fall',
                           'account': m['account'], 'fold': m['fold'], 'fid': m['fid']}
                    for k in range(30):
                        rec[f'f{k}'] = float(np.clip(f_win[k], 0, 2))
                        rec[f'a{k}'] = float(np.clip(a_win[k], 0, 2))
                        rec[f'd{k}'] = float(np.clip(d_win[k], 0, 2)) if np.isfinite(d_win[k]) else np.nan
                    trans_rows.append(rec)
                    cnt += 1
    return rows, trans_rows

if __name__ == '__main__':
    idx = pd.read_parquet(DB / 'flights_index.parquet', filters=[('op_bucket', '=', 'spread')])
    idx = idx[idx['gps_cross_qc_pass'] & idx['drone_type'].isin(['T100S', 'T70P', 'T60'])].copy()
    idx['fid'] = idx['rid'].map(fid_of)
    idx['account'] = idx['owner_hash'].map(acc_of)
    idx['fold'] = idx['account'].map(lambda s: int(s, 16) % 5)

    tag = pd.read_parquet(V2_TAG)[['fid', '分组', 'distance', 'n_pairs']].copy()
    tag['mode_grp'] = tag['分组'].map({'自动': 'auto', '手动': 'manual', '混合': 'mixed'}).fillna('other')
    m = idx.merge(tag[['fid', 'mode_grp', 'distance', 'n_pairs']], on='fid', how='inner')
    m = m[m['mode_grp'].isin(['auto', 'manual'])].copy()
    print(f'Matched QC-passed T100S/T70P/T60 auto/manual flights: {len(m)}', flush=True)

    tasks = []
    for shard, g in m.groupby('parquet_shard'):
        md = {r.rid: {'fid': r.fid, 'account': r.account, 'fold': int(r.fold),
                      'drone_type': r.drone_type, 'mode_grp': r.mode_grp,
                      'work_date': str(r.work_date),
                      'pass_dist_m': float(r.distance) if pd.notna(r.distance) else np.nan,
                      'n_pairs': int(r.n_pairs) if pd.notna(r.n_pairs) else 0}
              for r in g.itertuples()}
        tasks.append((shard, md))

    all_rows, all_trans = [], []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for r, tr in ex.map(process_shard, tasks):
            all_rows.extend(r)
            all_trans.extend(tr)

    rdf = pd.DataFrame(all_rows)
    tdf = pd.DataFrame(all_trans)
    rdf.to_parquet(OUT / 'channel_audit_flights.parquet', index=False)
    tdf.to_parquet(OUT / 'channel_audit_transients.parquet', index=False)

    print('=== Summary by Airframe x Mode ===')
    sub = rdf[rdf['dm_hopper_kg'].between(5, 120)].copy()
    grp = sub.groupby(['drone_type', 'mode_grp'])
    summary = grp.agg(
        n_flights=('fid', 'count'),
        n_accounts=('account', 'nunique'),
        dm_med=('dm_hopper_kg', 'median'),
        k_flow_p10=('k_hopper_flow', lambda s: np.nanpercentile(s.dropna(), 10)),
        k_flow_p50=('k_hopper_flow', 'median'),
        k_flow_p90=('k_hopper_flow', lambda s: np.nanpercentile(s.dropna(), 90)),
        k_auger_p10=('k_hopper_auger', lambda s: np.nanpercentile(s.dropna(), 10)),
        k_auger_p50=('k_hopper_auger', 'median'),
        k_auger_p90=('k_hopper_auger', lambda s: np.nanpercentile(s.dropna(), 90)),
        corr_fa_med=('corr_fa', 'median'),
        corr_fv_med=('corr_fv', 'median'),
        corr_av_med=('corr_av', 'median'),
        disc_rpm_med=('med_disc_rpm', 'median'),
        auger_med=('med_auger', 'median'),
        vxy_med=('med_vxy', 'median'),
        rad_h_med=('med_radar_h', 'median'),
        swath_set_med=('med_swath', 'median'),
        pass_dist_med=('pass_dist_m', 'median'),
    )
    summary.to_csv(OUT / 'channel_audit_summary.csv')
    print(summary.to_string())
    print(f'Transients extracted: {len(tdf)}', flush=True)
