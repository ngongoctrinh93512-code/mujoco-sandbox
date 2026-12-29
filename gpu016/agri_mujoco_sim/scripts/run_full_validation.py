"""End-to-End MuJoCo 500 Hz Closed-Loop Validation & Literature Benchmark Comparison.

Runs:
  1. Fertilizer calibration anchor (OFF-NEWGEN-EFFWIDTH-CV30-H3-1100RPM -> 10.0 m).
  2. Fertilizer 5-strip paddy bund field comparison: DJI Uniform vs Bund-Aware Predictive (MuJoCo 500 Hz).
  3. Spraying 5-strip rice canopy (H=0.9m, LAI=3.5, crosswind 3.5 m/s, 32C/45%RH):
     DJI Uniform vs Drift-Mitigation Adaptive (MuJoCo 500 Hz).
  4. Real 10Hz Closed-Loop MuJoCo Replay on 10 real spreading flights + 10 real spraying flights
     from /data/zh_dji_session41 (measuring 3D pos RMSE, mass RMSE, power MAE, energy MRE/R^2, SOC RMSE).
  5. Extracts compact 10-flight benchmark parquets into /data/agri_mujoco_sim/data/ for Mac delivery.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from core import build_regular_bund_scene, build_scene_from_10hz_flight, WindConfig
from fertilizer import (
    FertilizerSpreadMuJoCoEnv,
    UniformSpreadPolicy,
    BundAwarePredictivePolicy,
    evaluate_single_pass_anchor,
)
from spraying import (
    CropSprayMuJoCoEnv,
    UniformSprayPolicy,
    DriftMitigationAdaptivePolicy,
    DropletConfig,
    CanopyProfile,
    centrifugal_vmd_um,
)

ROOT = Path('/data/agri_mujoco_sim')
DATA_10HZ = ROOT / 'data_10hz'
OUT_DATA = ROOT / 'data'
OUT_DATA.mkdir(parents=True, exist_ok=True)


def _replay_spread_one(args):
    rid, dt_name, df_sub = args
    t0 = time.time()
    sc = build_scene_from_10hz_flight(df_sub, rid)
    af = dt_name if dt_name in ('T100S', 'T100', 'T60', 'T50') else 'T100S'
    env = FertilizerSpreadMuJoCoEnv(scene=sc, airframe=af, backend='mujoco', grid_cell_m=1.0)
    res = env.replay_10hz_flight(df_sub, rid)
    res['wall_s'] = round(time.time() - t0, 2)
    res['realtime_factor'] = round(res['duration_s'] / max(res['wall_s'], 0.01), 1)
    return res


def _replay_spray_one(args):
    rid, dt_name, df_sub = args
    t0 = time.time()
    sc = build_scene_from_10hz_flight(df_sub, rid, canopy_height_m=0.90, canopy_lai=3.5)
    af = dt_name if dt_name in ('T100S', 'T100', 'T60', 'T50') else 'T100S'
    env = CropSprayMuJoCoEnv(scene=sc, airframe=af, backend='mujoco', grid_cell_m=1.0)
    res = env.replay_10hz_flight(df_sub, rid)
    res['wall_s'] = round(time.time() - t0, 2)
    res['realtime_factor'] = round(res['duration_s'] / max(res['wall_s'], 0.01), 1)
    return res


def main():
    report: Dict[str, Any] = {}
    t_start = time.time()

    # 1. Fertilizer Calibration Anchor
    print('=== [1/5] Fertilizer Calibration Anchor ===', flush=True)
    anc = evaluate_single_pass_anchor(H_m=3.0, omega_rpm=1100.0, v_forward=5.0, n_parcels=80000)
    report['fertilizer_anchor'] = anc
    print(json.dumps(anc, ensure_ascii=False), flush=True)

    # 2. Fertilizer 5-strip Bund Field (MuJoCo 500Hz)
    print('\n=== [2/5] Fertilizer MuJoCo 500Hz Bund Field Comparison ===', flush=True)
    sc_bund = build_regular_bund_scene()
    spread_cmp = {}
    for pol in (
        UniformSpreadPolicy(target_kg_per_mu=20.0, swath_m=8.0),
        BundAwarePredictivePolicy(target_kg_per_mu=20.0, swath_m=8.0),
    ):
        t0 = time.time()
        env = FertilizerSpreadMuJoCoEnv(
            scene=sc_bund, airframe='T100S', backend='mujoco',
            init_payload_kg=75.0, work_height_m=3.0, cruise_speed_ms=6.0, swath_m=8.0,
            wind_cfg=WindConfig(wind_speed_ms=2.0, wind_dir_deg=0.0, gust_amp_ms=0.35),
        )
        res = env.run_episode(pol)
        res['wall_s'] = round(time.time() - t0, 2)
        spread_cmp[pol.name] = res
        print(f'  [{pol.name}]', json.dumps(res, ensure_ascii=False), flush=True)
    report['fertilizer_bund_comparison'] = spread_cmp

    # 3. Spraying 5-strip Canopy + Hot/Dry Crosswind Comparison (MuJoCo 500Hz)
    print('\n=== [3/5] Spraying MuJoCo 500Hz Canopy + Crosswind Drift Comparison ===', flush=True)
    sc_can = build_regular_bund_scene(canopy_height_m=0.90, canopy_lai=3.5)
    spray_cmp = {}
    for pol in (
        UniformSprayPolicy(target_l_per_mu=2.5, swath_m=8.0, nozzle_rpm_ratio=0.65),
        DriftMitigationAdaptivePolicy(target_l_per_mu=2.5, swath_m=8.0),
    ):
        t0 = time.time()
        env = CropSprayMuJoCoEnv(
            scene=sc_can, airframe='T100S', backend='mujoco',
            init_tank_kg=75.0, work_height_m=3.0, cruise_speed_ms=4.5, swath_m=8.0,
            wind_cfg=WindConfig(wind_speed_ms=3.5, wind_dir_deg=0.0, gust_amp_ms=0.5),
            droplet_cfg=DropletConfig(temp_c=32.0, rh_pct=45.0),
            canopy=CanopyProfile(height_m=0.90, lai=3.5),
        )
        res = env.run_episode(pol)
        res['wall_s'] = round(time.time() - t0, 2)
        spray_cmp[pol.name] = res
        print(f'  [{pol.name}]', json.dumps(res, ensure_ascii=False), flush=True)
    report['spraying_drift_comparison'] = spray_cmp

    # Also evaluate speed of reduced backend (for RL training throughput benchmark)
    t_red = time.time()
    env_red = CropSprayMuJoCoEnv(scene=sc_can, airframe='T100S', backend='reduced', init_tank_kg=75.0)
    res_red = env_red.run_episode(UniformSprayPolicy())
    red_wall = time.time() - t_red
    report['reduced_backend_benchmark'] = {
        'flight_time_s': res_red.get('flight_time_s'),
        'wall_s': round(red_wall, 3),
        'realtime_speedup': round(float(res_red.get('flight_time_s', 0)) / max(red_wall, 1e-4), 1),
    }

    # 4. Real 10Hz Closed-Loop MuJoCo Replay (10 Spreading + 10 Spraying flights)
    print('\n=== [4/5] Real 10Hz Closed-Loop MuJoCo 500Hz Replay ===', flush=True)
    calib = json.loads((DATA_10HZ / 'empirical_10hz_calibration.json').read_text())
    (OUT_DATA / 'empirical_10hz_calibration.json').write_text(json.dumps(calib, indent=2, ensure_ascii=False))

    for tag, fn in (('spread', _replay_spread_one), ('spray', _replay_spray_one)):
        b_list = calib[tag]['benchmark_flights'][:10]
        rids = [b['record_id'] for b in b_list]
        df_all = pd.read_parquet(DATA_10HZ / f'{tag}_10hz_trajectories.parquet')
        df_bench = df_all[df_all['record_id'].isin(rids)].copy()
        df_bench.to_parquet(OUT_DATA / f'benchmark_{tag}_10hz.parquet', index=False, compression='zstd')

        tasks = [(b['record_id'], b['drone_type'], df_bench[df_bench['record_id'] == b['record_id']].copy()) for b in b_list]
        results = []
        with cf.ProcessPoolExecutor(max_workers=10) as ex:
            for r in ex.map(fn, tasks):
                results.append(r)

        pos_rmses = [r['pos_3d_rmse_m'] for r in results]
        mass_rmses = [r['mass_rmse_kg'] for r in results]
        e_errs = [r['energy_err_pct'] for r in results if r['energy_err_pct'] is not None]
        p_maes = [r['power_mae_kw'] for r in results if r['power_mae_kw'] is not None]
        soc_errs = [abs(r['sim_soc_drop_pct'] - r['true_soc_drop_pct']) for r in results if r['true_soc_drop_pct'] is not None]
        rt_factors = [r['realtime_factor'] for r in results]
        # Flight-level energy R^2 across the 10 replayed flights
        t_wh = np.array([r['true_energy_wh'] for r in results if r['true_energy_wh'] is not None])
        s_wh = np.array([r['sim_energy_wh'] for r in results if r['true_energy_wh'] is not None])
        e_r2 = 1.0 - float(np.sum((t_wh - s_wh) ** 2)) / max(float(np.sum((t_wh - t_wh.mean()) ** 2)), 1e-9) if len(t_wh) >= 3 else None

        agg = {
            'n_replayed': len(results),
            'pos_3d_rmse_median_m': round(float(np.median(pos_rmses)), 3),
            'mass_rmse_median_kg': round(float(np.median(mass_rmses)), 3),
            'power_mae_median_kw': round(float(np.median(p_maes)), 3) if p_maes else None,
            'energy_mre_median_pct': round(float(np.median(e_errs)), 2) if e_errs else None,
            'energy_r2': round(e_r2, 4) if e_r2 is not None else None,
            'soc_drop_mae_pp': round(float(np.mean(soc_errs)), 2) if soc_errs else None,
            'mujoco_500hz_realtime_factor_med': round(float(np.median(rt_factors)), 1),
            'flights': results,
        }
        report[f'{tag}_10hz_mujoco_replay'] = agg
        print(f'  [{tag} 10Hz MuJoCo Replay] n={len(results)} pos_rmse={agg["pos_3d_rmse_median_m"]}m mass_rmse={agg["mass_rmse_median_kg"]}kg energy_R2={agg["energy_r2"]} energy_MRE={agg["energy_mre_median_pct"]}% soc_MAE={agg["soc_drop_mae_pp"]}pp speed={agg["mujoco_500hz_realtime_factor_med"]}x realtime', flush=True)

    # 5. Centrifugal Nozzle Dv50 Literature Alignment Check (Zhu, He, Wang et al. 2024)
    dv_check = [
        {'rpm': rpm, 'q_l_min_nozzle': q, 'dv50_um': round(centrifugal_vmd_um(rpm, q), 1)}
        for rpm in (6000, 9000, 11000, 14000, 17000)
        for q in (2.0, 5.0)
    ]
    report['spraying_atomizer_dv50_curve'] = dv_check
    report['total_elapsed_s'] = round(time.time() - t_start, 2)

    out_p = ROOT / 'outputs' / 'full_validation_report.json'
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f'\nSaved full validation report to {out_p} in {report["total_elapsed_s"]}s', flush=True)


if __name__ == '__main__':
    main()
