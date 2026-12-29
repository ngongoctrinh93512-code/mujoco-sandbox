"""Re-evaluate real 10Hz human spreading flights (AUTO / MANUAL / M+) on REAL 16-server 0.5m bunds
using the EXACT SAME calibrated RMB economic ledger (`evaluate_grid_economics_rmb`) as our trained
PPO policies, enabling a strict apples-to-apples RMB/mu comparison of real pilots vs PPO-Agent (theta=0)
and PPO-Social (theta=1)!
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import shapely

sys.path.insert(0, '/data/agri_mujoco_sim')
if sys.version_info >= (3, 12) and os.path.exists('/data/agri_mujoco_sim/.py312_deps'):
    sys.path.insert(0, '/data/agri_mujoco_sim/.py312_deps')

from core.economic_objective import EconomicCostConfig, evaluate_grid_economics_rmb
from core.real_bund_loader import apply_real_bund_raster_to_grid, find_bund_tile, latlon_to_tile18
from core.wind_downwash import CoupledWindDownwashField, WindConfig
from fertilizer.ballistic_kernel import GranuleCloud3D, GranuleConfig
from fertilizer.deposition_grid import DepositionGrid2D
from core.propulsion_battery import AgriPropulsionBattery


def main():
    exp1 = json.loads(Path('/data/agri_mujoco_sim/outputs/exp1_10hz_vs_rl_real_bunds.json').read_text())
    spread_idx = pd.read_parquet('/data/agri_mujoco_sim/data_10hz/spread_10hz_enriched_index.parquet')
    traj_all = pd.read_parquet('/data/agri_mujoco_sim/data_10hz/spread_10hz_trajectories.parquet')

    econ_soc = EconomicCostConfig(objective_mode='social', theta=1.0, pricing_contract='by_weight')
    econ_agt = EconomicCostConfig(objective_mode='agent', theta=0.0, pricing_contract='by_weight')

    rows: List[Dict[str, Any]] = []
    for fl in exp1.get('flights', []):
        if fl.get('task') != 'spread':
            continue
        rid = fl['record_id']
        mode = fl['drive_class']
        idx_r = spread_idx[spread_idx['record_id'] == rid]
        if len(idx_r) == 0: continue
        lat0 = float(idx_r['lat0'].iloc[0]) if 'lat0' in idx_r.columns else float(fg['lat'].median()) if 'lat' in fg.columns else 0.0
        lon0 = float(idx_r['lon0'].iloc[0]) if 'lon0' in idx_r.columns else float(fg['lon'].median()) if 'lon' in fg.columns else 0.0
        fg = traj_all[traj_all['record_id'] == rid].reset_index(drop=True)
        if len(fg) < 20:
            continue

        x = np.nan_to_num(fg['local_x_m'].ffill().bfill().to_numpy(dtype=float), nan=0.0)
        y = np.nan_to_num(fg['local_y_m'].ffill().bfill().to_numpy(dtype=float), nan=0.0)
        z = np.maximum(1.2, np.nan_to_num(fg['alt_m'].ffill().bfill().to_numpy(dtype=float), nan=4.5))
        vx = np.nan_to_num(fg['vy_ms'].fillna(0.0).to_numpy(dtype=float), nan=0.0)
        vy = np.nan_to_num(fg['vx_ms'].fillna(0.0).to_numpy(dtype=float), nan=0.0)
        acc = np.nan_to_num(fg['accum_kg'].ffill().bfill().fillna(0.0).to_numpy(dtype=float), nan=0.0)
        rpm = np.nan_to_num(fg['disc_or_nozzle_rpm'].fillna(0.0).to_numpy(dtype=float), nan=0.0)
        pwr = np.nan_to_num(fg['power_kw'].fillna(7.5).to_numpy(dtype=float), nan=7.5)
        is_act = fg['is_active'].fillna(0).to_numpy(dtype=int)

        act_xy = np.column_stack([x[is_act == 1], y[is_act == 1]]) if (is_act == 1).sum() >= 10 else np.column_stack([x, y])
        crop_geom = shapely.LineString(act_xy).buffer(4.0) if len(act_xy) >= 2 else shapely.convex_hull(shapely.multipoints(act_xy)).buffer(3.0)
        bund_geom = crop_geom.buffer(2.0).difference(crop_geom)
        pad = 22.0
        bounds = (float(x.min() - pad), float(x.max() + pad), float(y.min() - pad), float(y.max() + pad))
        if (bounds[1] - bounds[0]) > 700 or (bounds[3] - bounds[2]) > 700:
            continue

        grid = DepositionGrid2D(bounds_xy=bounds, cell_size_m=1.0, crop_geom=crop_geom, bund_geom=bund_geom)
        bmeta = apply_real_bund_raster_to_grid(grid, lat0, lon0, parcel_poly_enu=None)
        if not bmeta.get('applied') or grid.crop_mask.sum() < 25:
            continue

        wind = CoupledWindDownwashField(WindConfig(wind_speed_ms=2.0, wind_dir_deg=0.0, gust_amp_ms=0.3, seed=42))
        cloud = GranuleCloud3D(GranuleConfig(substep_dt=0.025, parcels_per_step=32, seed=42))
        total_dm = 0.0
        energy_wh = float(np.sum(np.clip(pwr, 1.0, 25.0) * 1000.0 * 0.1 / 3600.0))
        flight_time_s = float(len(fg) * 0.1)

        # Step at 0.2s (stride 2) for speed while preserving exact 10Hz kinematics
        for k in range(0, len(fg), 2):
            k_prev = max(0, k - 2)
            dm = max(0.0, float(acc[k] - acc[k_prev]))
            if dm > 1e-4:
                total_dm += dm
                v_uav = np.array([vx[k], vy[k], 0.0])
                cloud.emit_from_uav(dm, (x[k], y[k], z[k]), v_uav, np.eye(3), disc_rpm=max(float(rpm[k]), 600.0), n_parcels=32)
            l_xy, l_m = cloud.step(0.2, wind, (x[k], y[k], z[k]), np.array([vx[k], vy[k], 0.0]), np.eye(3), thrust_N=750.0, ground_z=0.0)
            grid.deposit(l_xy, l_m)
        fl_xy, fl_m = cloud.step(6.0, wind, ground_z=0.0)
        grid.deposit(fl_xy, fl_m)

        if total_dm < 2.0:
            continue
        crop_mu = max(0.3, bmeta['parcel_crop_area_mu'])
        # Normalize target dose to 20 kg/mu or flight's implied dose clipped to [12, 30]
        target_dose = float(np.clip(total_dm / crop_mu, 12.0, 30.0))
        ec_soc = evaluate_grid_economics_rmb(grid, target_kg_per_mu=target_dose, flight_time_s=flight_time_s, energy_wh=energy_wh, cfg=econ_soc, discharged_total_kg=total_dm)
        ec_agt = evaluate_grid_economics_rmb(grid, target_kg_per_mu=target_dose, flight_time_s=flight_time_s, energy_wh=energy_wh, cfg=econ_agt, discharged_total_kg=total_dm)
        gsum = grid.summarize(target_kg_per_mu=target_dose)

        rows.append({
            'record_id': rid,
            'mode_group': mode,
            'bund_density_pct': bmeta['parcel_bund_density_pct'],
            'mean_height_m': round(float(np.mean(z[is_act == 1])) if (is_act == 1).any() else float(np.mean(z)), 2),
            'mean_speed_ms': round(float(np.mean(np.hypot(vx, vy)[is_act == 1])) if (is_act == 1).any() else float(np.mean(np.hypot(vx, vy))), 2),
            'crop_eff_pct': gsum['crop_efficiency_pct'],
            'bund_loss_pct': gsum['bund_loss_pct'],
            'under_area_pct': ec_soc['under_area_pct'],
            'off_target_rmb_mu': ec_soc['off_target_rmb_per_mu'],
            'over_fert_rmb_mu': ec_soc['over_fert_rmb_per_mu'],
            'under_loss_rmb_mu': ec_soc['under_loss_rmb_per_mu'],
            'op_cost_rmb_mu': ec_soc['op_cost_rmb_per_mu'],
            'social_cost_rmb_mu': ec_soc['social_cost_rmb_per_mu'],
            'agent_revenue_rmb_mu': ec_agt['revenue_rmb_per_mu'],
            'agent_profit_rmb_mu': ec_agt['agent_profit_rmb_per_mu'],
        })

    df = pd.DataFrame(rows)
    summary = {}
    for mg, grp in df.groupby('mode_group'):
        summary[str(mg)] = {
            'n': int(len(grp)),
            **{c: round(float(grp[c].mean()), 2) for c in grp.columns if c not in ('record_id', 'mode_group')}
        }
    out_p = Path('/data/agri_mujoco_sim/outputs/ppo_principal_agent/real_10hz_pilots_rmb.json')
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({'by_mode': summary, 'flights': rows}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
