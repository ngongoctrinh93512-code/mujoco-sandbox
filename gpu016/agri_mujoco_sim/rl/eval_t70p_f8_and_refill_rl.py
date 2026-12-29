"""Step 3: Verify f8.5+f8.9 Complementary Fusion in 500Hz MuJoCo Replay +
Multi-Sortie Loadout & Adaptive Refill Joint Optimization (Full 65kg vs Half 35kg vs Yu Bag-Load vs RL Optimal).
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, '/data/agri_mujoco_sim')
sys.path.insert(0, '/data/zh_dji_session41')
if sys.version_info >= (3, 12) and os.path.exists('/data/agri_mujoco_sim/.py312_deps'):
    sys.path.insert(0, '/data/agri_mujoco_sim/.py312_deps')

import wire  # noqa: E402
from core.economic_objective import EconomicCostConfig  # noqa: E402
from fertilizer.refill_optimizer import (  # noqa: E402
    MissionLogisticsSpec,
    simulate_multi_sortie_logistics,
    solve_optimal_loadout_and_refill,
)
from fertilizer.spread_env import FertilizerSpreadMuJoCoEnv  # noqa: E402
from rl.verify_yuxiaowei_10hz_spread import DB_PATH, DETAILS_DIR, decode_yu_bin_10hz  # noqa: E402

OUT_DIR = Path('/data/agri_mujoco_sim/outputs/t70p_f8_calibration')
OUT_DIR.mkdir(parents=True, exist_ok=True)


def attach_f85_f87_f88(fg: pd.DataFrame, rid: str) -> pd.DataFrame:
    """Attach raw 10Hz f8.5 (instant flow g/s), f8.7 (scale valid), f8.8 (auger rpm) directly from {rid}.bin."""
    bp = DETAILS_DIR / f'{rid}.bin'
    samples = wire.parse(bp.read_bytes()).get(2, [])
    n = min(len(samples), len(fg))
    f85 = np.full(len(fg), np.nan, dtype=np.float32)
    f87 = np.zeros(len(fg), dtype=np.int8)
    f88 = np.full(len(fg), np.nan, dtype=np.float32)
    for i in range(n):
        s = wire.parse(samples[i])
        if 8 in s and s[8] and isinstance(s[8][0], (bytes, bytearray)):
            s8 = wire.parse(s[8][0])
            if 5 in s8 and s8[5]:
                f85[i] = float(s8[5][0])
            if 7 in s8 and s8[7]:
                f87[i] = int(bool(s8[7][0]))
            if 8 in s8 and s8[8]:
                f88[i] = float(s8[8][0])
    out = fg.copy()
    out['flow_raw'] = f85
    out['f87_valid'] = f87
    out['auger_or_pump_rpm'] = f88
    return out


def main():
    t0 = time.time()
    print('=== Verification A: 500 Hz MuJoCo Replay with f8.5+f8.9+f8.7 Complementary Fusion (n=15 T70P) ===', flush=True)
    mdf = pd.read_parquet('/data/agri_mujoco_sim/outputs/yuxiaowei_2025_2026_full_study/yu_4943_flights_master.parquet')
    db = sqlite3.connect(f'file:{DB_PATH}?mode=ro', uri=True)
    row_by_rid = {
        r[0]: r for r in db.execute(
            "select rid, work_date, stratum, location, plot_name, radar_height, manual_mode, drone_type from records where status='paired'"
        ).fetchall()
    }
    db.close()

    pool = mdf[
        (mdf['drone_type'] == 'T70P')
        & (mdf['d_remain_kg'] >= 15.0)
        & (mdf['soc_drop_pct'] >= 4.0)
        & (mdf['duration_s'] >= 40.0)
        & (mdf['duration_s'] <= 200.0)
    ]
    picks = [g.head(4) for _, g in pool.groupby('season')]
    sel = pd.concat(picks, ignore_index=True).drop_duplicates('record_id').head(15)

    fused_rows = []
    for _, r in sel.iterrows():
        rid = r['record_id']
        dec = decode_yu_bin_10hz(rid, row_by_rid[rid])
        if dec is None:
            continue
        _, fg = dec
        fg_rich = attach_f85_f87_f88(fg, rid)
        env = FertilizerSpreadMuJoCoEnv(airframe='T70P', backend='mujoco', grid_cell_m=1.0)
        rep = env.replay_10hz_flight(fg_rich, rid)
        fused_rows.append({
            'record_id': rid,
            'season': r['season'],
            'pos_3d_rmse_m': rep['pos_3d_rmse_m'],
            'mass_rmse_kg': rep['mass_rmse_kg'],
            'true_soc_drop_pct': rep['true_soc_drop_pct'],
            'sim_soc_drop_pct': rep['sim_soc_drop_pct'],
            'fusion_mode': rep['flow_fusion']['fusion_mode'],
            'granule_density_alpha': rep['flow_fusion'].get('granule_density_alpha'),
        })

    ts = np.array([x['true_soc_drop_pct'] for x in fused_rows if x['true_soc_drop_pct']], dtype=float)
    ss = np.array([x['sim_soc_drop_pct'] for x in fused_rows if x['true_soc_drop_pct']], dtype=float)
    fusion_summary = {
        'n_replayed': len(fused_rows),
        'n_fused_f85_f89': sum(1 for x in fused_rows if x['fusion_mode'] == 'fused_f85_f89'),
        'pos_3d_rmse_m': round(float(np.mean([x['pos_3d_rmse_m'] for x in fused_rows])), 3),
        'mass_rmse_kg': round(float(np.mean([x['mass_rmse_kg'] for x in fused_rows])), 3),
        'soc_drop_pearson_r': round(float(np.corrcoef(ts, ss)[0, 1]), 4),
        'soc_drop_mae_pp': round(float(np.mean(np.abs(ss - ts))), 2),
        'mean_granule_alpha': round(float(np.mean([x['granule_density_alpha'] for x in fused_rows if x['granule_density_alpha']])), 4),
    }
    print('FUSED 500Hz MUJOCO REPLAY:', json.dumps(fusion_summary, indent=2), flush=True)

    print('\n=== Verification B: Multi-Sortie Loadout & Adaptive Refill Joint Optimization (T70P DB2160) ===', flush=True)
    econ = EconomicCostConfig(objective_mode='social', theta=1.0, pricing_contract='by_weight')
    scenarios = [
        ('1.5亩_小碎梯田_夏追肥', MissionLogisticsSpec(1.5, 18.0, ferry_dist_m=30.0, work_speed_ms=4.0, work_height_m=3.2), 42.0),
        ('5.0亩_中等梯田_夏追肥', MissionLogisticsSpec(5.0, 18.0, ferry_dist_m=60.0, work_speed_ms=4.0, work_height_m=3.2), 42.0),
        ('11.1亩_自己路下2_夏追肥', MissionLogisticsSpec(11.1, 18.0, ferry_dist_m=45.0, work_speed_ms=4.0, work_height_m=3.0), 42.0),
        ('23.3亩_家武5_冬重底肥', MissionLogisticsSpec(23.3, 26.0, ferry_dist_m=80.0, work_speed_ms=4.8, work_height_m=5.0), 51.0),
        ('38.6亩_自己路上_夏追肥', MissionLogisticsSpec(38.6, 18.0, ferry_dist_m=120.0, work_speed_ms=4.0, work_height_m=3.2), 42.0),
        ('15.0亩_远距山坡200m_夏追肥', MissionLogisticsSpec(15.0, 18.0, ferry_dist_m=200.0, work_speed_ms=4.0, work_height_m=3.5), 42.0),
    ]

    refill_results = []
    for name, ms, yu_bag_kg in scenarios:
        r_full = simulate_multi_sortie_logistics(ms, nominal_load_kg=65.0, rth_reserve_kg=8.0, trim_final_sortie=False, econ=econ)
        r_half = simulate_multi_sortie_logistics(ms, nominal_load_kg=35.0, rth_reserve_kg=1.5, trim_final_sortie=True, econ=econ)
        r_yu = simulate_multi_sortie_logistics(ms, nominal_load_kg=yu_bag_kg, rth_reserve_kg=1.2, trim_final_sortie=True, econ=econ)
        opt_pack = solve_optimal_loadout_and_refill(ms, econ=econ)
        r_opt = opt_pack['optimal']
        row = {
            'scenario': name,
            'area_mu': ms.parcel_area_mu,
            'dose_kg_mu': ms.target_dose_kg_mu,
            'ferry_m': ms.ferry_dist_m,
            'total_need_kg': round(ms.parcel_area_mu * ms.target_dose_kg_mu, 1),
            'full_65kg_notrim': r_full,
            'half_35kg_trim': r_half,
            'yu_bag_real': r_yu,
            'rl_dp_optimal': r_opt,
            'saving_opt_vs_full_rmb_mu': round(r_full['ops_cost_rmb_per_mu'] - r_opt['ops_cost_rmb_per_mu'], 3),
            'saving_opt_vs_full_pct': round((r_full['ops_cost_rmb_per_mu'] - r_opt['ops_cost_rmb_per_mu']) / max(r_full['ops_cost_rmb_per_mu'], 1e-6) * 100.0, 1),
            'gap_yu_vs_opt_rmb_mu': round(r_yu['ops_cost_rmb_per_mu'] - r_opt['ops_cost_rmb_per_mu'], 3),
        }
        refill_results.append(row)
        print(
            f"  {name:24s} | Full65={r_full['ops_cost_rmb_per_mu']:.2f}¥/亩 ({r_full['wh_per_kg']:.1f}Wh/kg) | "
            f"Half35={r_half['ops_cost_rmb_per_mu']:.2f}¥/亩 | "
            f"Yu({yu_bag_kg:.0f}kg)={r_yu['ops_cost_rmb_per_mu']:.2f}¥/亩 | "
            f"Opt({r_opt['nominal_load_kg']:.0f}kg)={r_opt['ops_cost_rmb_per_mu']:.2f}¥/亩 ({r_opt['wh_per_kg']:.1f}Wh/kg, save={row['saving_opt_vs_full_pct']:.1f}% vs Full65)",
            flush=True,
        )

    out_p = OUT_DIR / 't70p_f8_fusion_and_refill_report.json'
    out_p.write_text(json.dumps({
        'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_s': round(time.time() - t0, 1),
        'fused_mujoco_500hz_validation': fusion_summary,
        'fused_flights': fused_rows,
        'multi_sortie_loadout_refill_study': refill_results,
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\nSAVED REPORT: {out_p}', flush=True)


if __name__ == '__main__':
    main()
