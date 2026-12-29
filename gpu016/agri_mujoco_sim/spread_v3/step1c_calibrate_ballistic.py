#!/usr/bin/env python3
"""Step 1C: Calibrate physical centrifugal spinner disc geometry (disc_R, eta)
so 3D ballistic + rotor downwash effective swath matches empirical 10Hz pass spacing
across the full (H_m, disc_rpm) operating envelope in BOTH Auto and Manual modes.
"""
import os, sys, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator

os.environ['OMP_NUM_THREADS'] = '1'
sys.path.insert(0, '/data/agri_mujoco_sim')

from fertilizer.ballistic_kernel import GranuleCloud3D, GranuleConfig
from core.wind_downwash import CoupledWindDownwashField, WindConfig

OUT = Path('/data/agri_mujoco_sim/spread_v3/out')

def eval_swath_for_params(disc_R, eta, H_vals, rpm_vals):
    wind = CoupledWindDownwashField(WindConfig(wind_speed_ms=0.0, gust_amp_ms=0.0),
                                    rotor_disk_area_m2=4*math.pi*0.72**2, arm_length_m=1.25, rotor_radius_m=0.72)
    R_eye = np.eye(3)
    cfg = GranuleConfig(disc_R=disc_R, eta=eta, v_exit_cv=0.18, alpha_deg=0.0, alpha_sigma_deg=5.0,
                        d_p_mean_m=2.5e-3, rho_fert=1600.0, drag_mode='schiller_naumann',
                        substep_dt=0.005, parcels_per_step=3000, use_downwash=True, seed=77)
    rows = []
    for H in H_vals:
        for rpm in rpm_vals:
            cloud = GranuleCloud3D(cfg)
            v_uav = np.array([5.5, 0.0, 0.0])
            pos_uav = np.array([0.0, 0.0, H])
            cloud.emit_from_uav(1.0, pos_uav + np.array([0, 0, -0.45]), v_uav, R_eye, float(rpm), n_parcels=3000)
            ly, lm = [], []
            for _ in range(40):
                xy, mm = cloud.step(0.1, wind, pos_uav, v_uav, R_eye, 950.0, 0.0)
                if len(mm):
                    ly.append(xy[:, 1]); lm.append(mm)
                if cloud.n_airborne == 0:
                    break
            ys = np.concatenate(ly); ms = np.concatenate(lm)
            bins = np.arange(-12.0, 12.25, 0.25)
            hist, edges = np.histogram(ys, bins=bins, weights=ms)
            centers = 0.5 * (edges[:-1] + edges[1:])
            w_p80 = float(np.percentile(ys, 90) - np.percentile(ys, 10))
            # Optimal uniform overlap swath: largest S with CV <= 0.25 (or minimum CV spacing)
            best_s = 2.0
            for S in np.arange(2.0, 11.5, 0.25):
                eval_y = np.arange(-S/2, S/2, 0.25)
                prof = np.zeros_like(eval_y)
                for k in (-2, -1, 0, 1, 2):
                    prof += np.interp(eval_y - k * S, centers, hist, left=0.0, right=0.0)
                mp = np.mean(prof)
                cv = float(np.std(prof) / mp) if mp > 1e-12 else 9.9
                if cv <= 0.25:
                    best_s = float(S)
            rows.append((H, rpm, best_s, w_p80))
    return pd.DataFrame(rows, columns=['H_m', 'disc_rpm', 'swath_cv25', 'w_p80'])

if __name__ == '__main__':
    rdf = pd.read_parquet(OUT / 'channel_audit_flights.parquet')
    sp = rdf[rdf['pass_dist_m'].between(2.5, 11.5) & rdf['med_disc_rpm'].between(550, 1250) & rdf['med_radar_h'].between(2.0, 9.5)].copy()
    # Bin observed (H, disc_rpm) to see empirical swath surface!
    sp['rpm_bin'] = (np.round(sp['med_disc_rpm'] / 100.0) * 100).astype(int)
    sp['h_bin'] = np.round(sp['med_radar_h']).clip(2, 8).astype(int)
    emp = sp.groupby(['mode_grp', 'rpm_bin']).agg(
        n=('fid', 'count'),
        med_H=('med_radar_h', 'median'),
        med_rpm=('med_disc_rpm', 'median'),
        obs_dist=('pass_dist_m', 'median'),
        set_swath=('med_swath', 'median'),
    ).reset_index()
    emp = emp[emp['n'] >= 30].copy()
    print('=== Empirical Pass Spacing by Mode x Disc RPM ===')
    print(emp.to_string(index=False), flush=True)

    # Search realistic DJI Agras spinner disc radius (0.10-0.14m = 20-28cm diameter) x eta (0.50-0.68)
    H_vals = [2.5, 4.0, 5.5, 7.5]
    rpm_vals = [600, 700, 800, 900, 1000, 1100, 1200]
    best = None
    for disc_R in [0.11, 0.12, 0.13, 0.14]:
        for eta in [0.52, 0.56, 0.60, 0.64]:
            tbl = eval_swath_for_params(disc_R, eta, H_vals, rpm_vals)
            interp = LinearNDInterpolator(tbl[['H_m', 'disc_rpm']].to_numpy(), tbl['swath_cv25'].to_numpy())
            pts = np.column_stack([emp['med_H'].clip(2.5, 7.5), emp['med_rpm'].clip(600, 1200)])
            pred = interp(pts)
            err = np.abs(pred - emp['obs_dist'].to_numpy())
            w_mae = float(np.average(err, weights=np.sqrt(emp['n'].to_numpy())))
            print(f'disc_R={disc_R:.2f}m, eta={eta:.2f} -> weighted MAE={w_mae:.3f}m, pred@1000rpm/4m={float(interp(4.0,1000)):.2f}m, pred@700rpm/3.6m={float(interp(3.6,700)):.2f}m', flush=True)
            if best is None or w_mae < best['w_mae']:
                best = {'disc_R': disc_R, 'eta': eta, 'w_mae': w_mae, 'tbl': tbl, 'pred': pred}

    print(f"\nBEST PHYSICAL SPINNER DISC: disc_R={best['disc_R']:.2f}m (diam {best['disc_R']*200:.0f}cm), eta={best['eta']:.2f}, weighted MAE={best['w_mae']:.3f}m")
    emp['phys_swath_v3'] = best['pred']
    emp['err_m'] = emp['phys_swath_v3'] - emp['obs_dist']
    emp.to_csv(OUT / 'step1_ballistic_calibrated_vs_emp.csv', index=False)
    best['tbl'].to_csv(OUT / 'step1_ballistic_v3_grid.csv', index=False)
    print(emp[['mode_grp', 'rpm_bin', 'n', 'med_H', 'obs_dist', 'set_swath', 'phys_swath_v3', 'err_m']].to_string(index=False))

    # Update actuator_params_v3.json with calibrated ballistic disc params
    p_path = OUT / 'actuator_params_v3.json'
    ap = json.loads(p_path.read_text())
    ap['ballistic_v3'] = {
        'disc_R_m': best['disc_R'],
        'eta': best['eta'],
        'v_exit_cv': 0.18,
        'alpha_deg': 0.0,
        'alpha_sigma_deg': 5.0,
        'd_p_mean_m': 2.5e-3,
        'rho_fert_kg_m3': 1600.0,
        'drag_mode': 'schiller_naumann',
        'weighted_swath_mae_m': best['w_mae'],
    }
    p_path.write_text(json.dumps(ap, indent=2, ensure_ascii=False))
    print('Updated actuator_params_v3.json with ballistic_v3!', flush=True)
