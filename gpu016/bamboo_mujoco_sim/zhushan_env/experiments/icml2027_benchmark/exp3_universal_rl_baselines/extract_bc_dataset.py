"""Extract authentic lap-level Behavioral Cloning transitions from real T100/T100S 10Hz flights.

Zero physics scaling, zero synthetic airframes, zero validation mountain info.
Outputs raw 13D observations (9D ZhushanSlingEnv reduced obs + 4D signal defaults)
paired with expert (continue_flag, payload_ratio, speed_ratio) targets.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

OUT_DIR = Path('/data/bamboo_mujoco_sim/zhushan_env/experiments/icml2027_benchmark/exp3_universal_rl_baselines')
EXPERT_DIR = Path('/data/bamboo_mujoco_sim/zhushan_env/expert_10hz')

AIRFRAME_SPECS = {
    'T100': {'cap_kg': 83.4, 'nominal_kwh': 2.1525, 'v_cruise': 11.65},
    'T100S': {'cap_kg': 93.4, 'nominal_kwh': 2.1525, 'v_cruise': 12.0},
}

REDUCED_OBS_SCALES = np.array(
    [100.0, 12.0, 1000.0, 500.0, 65.0, 15.0, 150.0, 4.0, 2000.0],
    dtype=np.float32,
)


def main() -> None:
    t0 = time.time()
    idx_df = pd.read_parquet(EXPERT_DIR / 'expert_index.parquet')
    valid = idx_df[
        idx_df['soc_start'].notna()
        & idx_df['soc_end'].notna()
        & (idx_df['n_load_laps_10hz'] >= 1)
        & idx_df['drone_type'].isin(['T100', 'T100S'])
    ].copy()
    valid_map = {
        str(r.record_id): {
            'drone_type': str(r.drone_type),
            'soc_start': float(r.soc_start),
            'soc_end': float(r.soc_end),
            'max_h_m': float(r.max_h_m) if np.isfinite(r.max_h_m) else 280.0,
            'max_v_m': float(r.max_v_m) if np.isfinite(r.max_v_m) else 75.0,
            'med_load_kg': float(r.med_load_kg) if np.isfinite(r.med_load_kg) else 67.0,
            'cruise_v_med': float(r.cruise_v_med) if np.isfinite(r.cruise_v_med) else 9.0,
        }
        for r in valid.itertuples(index=False)
    }
    valid_ids = set(valid_map.keys())
    print(f'Scanning {len(valid_ids)} valid SOC expert flights from 10Hz parquet...', flush=True)

    pf = pq.ParquetFile(EXPERT_DIR / 'expert_trajectories_10hz.parquet')
    obs_list = []
    act_cont_list = []
    act_pay_list = []
    act_spd_list = []
    drone_counts = {'T100': 0, 'T100S': 0}
    n_flights_used = 0

    for rg_i in range(pf.num_row_groups):
        df = pf.read_row_group(
            rg_i,
            columns=['record_id', 't_s', 'local_x_m', 'local_y_m', 'relative_height_m', 'vxy_ms', 'soc_raw', 'load_proxy_kg', 'is_loaded'],
        ).to_pandas()
        df = df[df['record_id'].isin(valid_ids)]
        if df.empty:
            continue
        for rid, g in df.groupby('record_id', sort=False):
            meta = valid_map[str(rid)]
            af = meta['drone_type']
            spec = AIRFRAME_SPECS[af]
            cap_kg = spec['cap_kg']
            nom_kwh = spec['nominal_kwh']
            v_nom = spec['v_cruise']

            loaded = g['is_loaded'].to_numpy(dtype=bool)
            if not loaded.any():
                continue
            # Find contiguous loaded segments >= 5s (50 samples at 10Hz)
            edges = np.diff(np.concatenate(([False], loaded, [False])).astype(np.int8))
            starts = np.where(edges == 1)[0]
            ends = np.where(edges == -1)[0]
            segs = [(int(s), int(e)) for s, e in zip(starts, ends) if (e - s) >= 50]
            if not segs:
                continue

            soc_arr = g['soc_raw'].to_numpy(dtype=np.float64)
            lx = g['local_x_m'].to_numpy(dtype=np.float64)
            ly = g['local_y_m'].to_numpy(dtype=np.float64)
            rz = g['relative_height_m'].to_numpy(dtype=np.float64)
            vxy = g['vxy_ms'].to_numpy(dtype=np.float64)
            load_arr = g['load_proxy_kg'].to_numpy(dtype=np.float64)

            # Estimate route geometry from real 10Hz loaded legs
            d_list, dh_list = [], []
            lap_infos = []
            for s, e in segs:
                dx = lx[e - 1] - lx[s]
                dy = ly[e - 1] - ly[s]
                dh = rz[e - 1] - rz[s]
                d_seg = float(math.hypot(dx, dy))
                if d_seg < 25.0:
                    continue
                d_list.append(d_seg)
                dh_list.append(float(dh))

                soc_s_vals = soc_arr[max(0, s - 10):min(len(soc_arr), s + 20)]
                soc_e_vals = soc_arr[max(0, e - 10):min(len(soc_arr), e + 30)]
                soc_s_v = float(np.nanmedian(soc_s_vals)) if np.isfinite(soc_s_vals).any() else np.nan
                soc_e_v = float(np.nanmedian(soc_e_vals)) if np.isfinite(soc_e_vals).any() else np.nan
                q_med = float(np.nanmedian(load_arr[s:e]))
                if not np.isfinite(q_med) or q_med < 15.0:
                    q_med = meta['med_load_kg']
                v_fast = vxy[s:e]
                v_fast = v_fast[np.isfinite(v_fast) & (v_fast > 3.0)]
                v_cr = float(np.percentile(v_fast, 80)) if len(v_fast) >= 10 else meta['cruise_v_med']
                lap_infos.append({
                    'soc_start': soc_s_v,
                    'soc_end': soc_e_v,
                    'q_kg': float(np.clip(q_med, 0.30 * cap_kg, cap_kg)),
                    'v_cr': float(np.clip(v_cr, 0.70 * v_nom, 1.30 * v_nom)),
                })

            if not lap_infos:
                continue

            d_m = float(np.median(d_list))
            dh_m = float(np.median(dh_list))
            slope_deg = float(np.clip(math.degrees(math.atan2(abs(dh_m), max(d_m, 10.0))), 3.0, 55.0))
            wind_est = 3.0
            elev_est = 620.0
            n_laps = len(lap_infos)
            n_flights_used += 1
            drone_counts[af] += 1

            # Interpolate missing lap-end SOC linearly between meta soc_start & soc_end if needed
            for k in range(n_laps):
                if not np.isfinite(lap_infos[k]['soc_end']):
                    frac = (k + 1) / max(n_laps, 1)
                    lap_infos[k]['soc_end'] = meta['soc_start'] - frac * (meta['soc_start'] - meta['soc_end'])
                if not np.isfinite(lap_infos[k]['soc_start']):
                    frac = k / max(n_laps, 1)
                    lap_infos[k]['soc_start'] = meta['soc_start'] - frac * (meta['soc_start'] - meta['soc_end'])

            # Pre-lap 0 decision (always continue on real sortie) + post-lap decisions
            for k in range(n_laps):
                # Decision BEFORE lap k+1 (at lap_idx = k, soc = lap_infos[k]['soc_start'])
                soc_k = float(np.clip(lap_infos[k]['soc_start'], 0.0, 100.0))
                raw9 = np.array([soc_k, float(k), d_m, dh_m, slope_deg, wind_est, cap_kg, nom_kwh, elev_est], dtype=np.float32) / REDUCED_OBS_SCALES
                sig4 = np.array([1.0, 0.75, 0.20, 0.08], dtype=np.float32)
                obs13 = np.concatenate([raw9, sig4])
                pay_r = float(np.clip((lap_infos[k]['q_kg'] / cap_kg - 0.30) / 0.70, 0.0, 1.0))
                spd_r = float(np.clip((lap_infos[k]['v_cr'] / v_nom - 0.70) / 0.60, 0.0, 1.0))
                obs_list.append(obs13)
                act_cont_list.append(1.0)
                act_pay_list.append(pay_r)
                act_spd_list.append(spd_r)

            # Final post-lap STOP/SWAP decision (after lap n_laps)
            soc_end = float(np.clip(lap_infos[-1]['soc_end'], 0.0, 100.0))
            raw9_end = np.array([soc_end, float(n_laps), d_m, dh_m, slope_deg, wind_est, cap_kg, nom_kwh, elev_est], dtype=np.float32) / REDUCED_OBS_SCALES
            sig4_end = np.array([1.0, 0.75, 0.20, 0.08], dtype=np.float32)
            obs_list.append(np.concatenate([raw9_end, sig4_end]))
            act_cont_list.append(0.0)
            act_pay_list.append(float(np.clip((lap_infos[-1]['q_kg'] / cap_kg - 0.30) / 0.70, 0.0, 1.0)))
            act_spd_list.append(float(np.clip((lap_infos[-1]['v_cr'] / v_nom - 0.70) / 0.60, 0.0, 1.0)))

    X = np.asarray(obs_list, dtype=np.float32)
    y_cont = np.asarray(act_cont_list, dtype=np.float32)
    y_pay = np.asarray(act_pay_list, dtype=np.float32)
    y_spd = np.asarray(act_spd_list, dtype=np.float32)

    np.savez_compressed(
        OUT_DIR / 'bc_dataset_real_10hz.npz',
        X=X, y_cont=y_cont, y_pay=y_pay, y_spd=y_spd,
    )
    meta_out = {
        'n_flights_used': n_flights_used,
        'drone_counts': drone_counts,
        'n_samples': int(len(X)),
        'continue_rate': float(y_cont.mean()),
        'mean_pay_ratio': float(y_pay.mean()),
        'mean_spd_ratio': float(y_spd.mean()),
        'mean_soc_at_stop': float((X[y_cont < 0.5, 0] * 100.0).mean()),
        'mean_soc_at_cont': float((X[y_cont > 0.5, 0] * 100.0).mean()),
        'elapsed_s': round(time.time() - t0, 2),
    }
    (OUT_DIR / 'bc_dataset_meta.json').write_text(json.dumps(meta_out, indent=2) + '\n')
    print('BC_DATASET_READY:', json.dumps(meta_out), flush=True)


if __name__ == '__main__':
    main()
