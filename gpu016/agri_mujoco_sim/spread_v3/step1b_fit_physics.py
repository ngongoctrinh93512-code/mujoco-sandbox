#!/usr/bin/env python3
"""Step 1B: First-Principles Electromechanical Actuator, Hopper Mass, Battery SOC,
and Ballistic Swath Calibration across (T100S, T70P, T60) x (auto, manual).
Evaluated strictly out-of-account (5-fold grouped CV) AND with 1st-flight/day material calibration.
"""
import os, sys, json, math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize, nnls
from scipy.interpolate import LinearNDInterpolator

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
sys.path.insert(0, '/data/agri_mujoco_sim')

from fertilizer.ballistic_kernel import GranuleCloud3D, GranuleConfig
from core.wind_downwash import CoupledWindDownwashField, WindConfig
from core.airframes import get_airframe_spec

DB = Path('/data/dji_agras_db_20261219/tables')
OUT = Path('/data/agri_mujoco_sim/spread_v3/out')
N_WORKERS = int(os.getenv('N_WORKERS', '32'))


def extract_transients_shard(args):
    shard_rel, meta_dict = args
    cols = ['rid', 't_s', 'vxy', 'vup', 'radar_alt_m', 'soc_pct',
            'spread_on', 'spread_rate', 'disc_rpm', 'spread_valve', 'hopper_g']
    df = pq.read_table(DB / shard_rel, columns=cols, use_threads=False).to_pandas()
    trans = []
    soc_rows = []
    for rid, g in df.groupby('rid', sort=False):
        if rid not in meta_dict:
            continue
        m = meta_dict[rid]
        t = g['t_s'].to_numpy(float)
        n = len(t)
        if n < 300:
            continue
        dt = np.diff(t, prepend=t[0])
        if not np.all((dt[1:] > 0.085) & (dt[1:] < 0.115)):
            continue
        dt[0] = 0.1
        on = (g['spread_on'].to_numpy(float) == 1.0)
        flow = np.nan_to_num(g['disc_rpm'].to_numpy(float), nan=0.0) * 0.001
        auger = np.nan_to_num(g['spread_valve'].to_numpy(float), nan=0.0)
        disc = np.nan_to_num(g['spread_rate'].to_numpy(float), nan=0.0)
        vxy = np.nan_to_num(g['vxy'].to_numpy(float), nan=0.0)
        vup = np.nan_to_num(g['vup'].to_numpy(float), nan=0.0)
        hop = g['hopper_g'].to_numpy(float) * 0.001
        soc = g['soc_pct'].to_numpy(float)

        valid_soc = np.isfinite(soc) & (soc > 5) & (soc <= 100)
        if valid_soc.sum() > 200 and np.isfinite(hop).sum() > 200:
            s0, s1 = float(soc[valid_soc][0]), float(soc[valid_soc][-1])
            dsoc = s0 - s1
            if 2.0 <= dsoc <= 85.0:
                hop_f = pd.Series(hop).ffill().bfill().to_numpy()
                empty_kg = float(get_airframe_spec(m['drone_type'])['empty_kg'])
                m_tot = empty_kg + np.clip(hop_f, 0, 110)
                vh2 = 16.0
                f_ind_hov = float(np.sum((m_tot ** 1.5) * (1.0 / (1.0 + (vxy ** 2) / vh2)) * dt))
                f_ind_fwd = float(np.sum((m_tot ** 1.5) * ((vxy ** 2) / (vh2 + vxy ** 2)) * dt))
                f_climb = float(np.sum(m_tot * 9.81 * np.maximum(vup, 0.0) * dt)) / 1000.0
                f_para = float(np.sum((vxy ** 3) * dt)) / 1000.0
                f_dur = float(t[-1] - t[0])
                f_act = float(on.sum() * 0.1)
                soc_rows.append({
                    'fid': m['fid'], 'account': m['account'], 'fold': m['fold'],
                    'drone_type': m['drone_type'], 'mode_grp': m['mode_grp'],
                    'soc_start': s0, 'soc_end': s1, 'dsoc': dsoc,
                    'f_ind_hov': f_ind_hov, 'f_ind_fwd': f_ind_fwd,
                    'f_climb': f_climb, 'f_para': f_para, 'f_dur': f_dur, 'f_act': f_act,
                    'mean_mass': float(np.mean(m_tot)), 'mean_vxy': float(np.mean(vxy)),
                })

        flips = np.flatnonzero(np.diff(on.astype(np.int8)) != 0) + 1
        cnt = 0
        for idx in flips:
            if cnt >= 6 or idx < 15 or idx + 25 >= n:
                continue
            is_rise = bool(on[idx])
            if is_rise:
                if on[idx-10:idx].any() or (~on[idx:idx+20]).any():
                    continue
                pf = float(np.median(flow[idx+12:idx+22]))
                pa = float(np.median(auger[idx+12:idx+22]))
                pd_ = float(np.median(disc[idx+12:idx+22]))
                if pf < 0.15 or pa < 10.0:
                    continue
                fw = flow[idx-5:idx+25] / pf
                aw = auger[idx-5:idx+25] / pa
                dw = disc[idx-5:idx+25] / max(pd_, 100.0) if pd_ > 200 else np.full(30, np.nan)
            else:
                if (~on[idx-15:idx]).any() or on[idx:idx+12].any():
                    continue
                pf = float(np.median(flow[idx-10:idx-2]))
                pa = float(np.median(auger[idx-10:idx-2]))
                pd_ = float(np.median(disc[idx-10:idx-2]))
                if pf < 0.15 or pa < 10.0:
                    continue
                fw = flow[idx-5:idx+25] / pf
                aw = auger[idx-5:idx+25] / pa
                dw = disc[idx-5:idx+25] / max(pd_, 100.0) if pd_ > 200 else np.full(30, np.nan)
            rec = {
                'drone_type': m['drone_type'], 'mode_grp': m['mode_grp'],
                'edge': 'rise' if is_rise else 'fall', 'account': m['account'], 'fold': m['fold'],
                'plat_flow': pf, 'plat_auger': pa, 'plat_disc': pd_,
            }
            for k in range(30):
                rec[f'f{k}'] = float(np.clip(fw[k], 0, 2.5))
                rec[f'a{k}'] = float(np.clip(aw[k], 0, 2.5))
                rec[f'd{k}'] = float(np.clip(dw[k], 0, 2.5)) if np.isfinite(dw[k]) else np.nan
            trans.append(rec)
            cnt += 1
    return trans, soc_rows


def fit_first_order_deadtime(t_arr, y_obs, is_rise=True):
    if is_rise:
        def loss(p):
            td, tau, y0 = p
            tau = max(tau, 0.02)
            pred = np.where(t_arr <= td, y0, y0 + (1.0 - y0) * (1.0 - np.exp(-(t_arr - td) / tau)))
            return float(np.mean((pred - y_obs) ** 2))
        res = minimize(loss, [0.1, 0.4, 0.0], bounds=[(-0.3, 1.0), (0.03, 3.0), (0.0, 0.3)], method='L-BFGS-B')
        td, tau, y0 = res.x
        pred = np.where(t_arr <= td, y0, y0 + (1.0 - y0) * (1.0 - np.exp(-(t_arr - td) / tau)))
        return {'dead_time_s': float(td), 'tau_s': float(tau), 'y0': float(y0),
                'rmse': float(np.sqrt(np.mean((pred - y_obs) ** 2))), 'pred': pred.tolist()}
    else:
        def loss(p):
            td, tau, yinf = p
            tau = max(tau, 0.02)
            pred = np.where(t_arr <= td, 1.0, yinf + (1.0 - yinf) * np.exp(-(t_arr - td) / tau))
            return float(np.mean((pred - y_obs) ** 2))
        res = minimize(loss, [0.1, 0.3, 0.0], bounds=[(-0.3, 1.0), (0.03, 3.0), (0.0, 0.3)], method='L-BFGS-B')
        td, tau, yinf = res.x
        pred = np.where(t_arr <= td, 1.0, yinf + (1.0 - yinf) * np.exp(-(t_arr - td) / tau))
        return {'dead_time_s': float(td), 'tau_s': float(tau), 'yinf': float(yinf),
                'rmse': float(np.sqrt(np.mean((pred - y_obs) ** 2))), 'pred': pred.tolist()}


def compute_ballistic_swath_table():
    rows = []
    wind = CoupledWindDownwashField(WindConfig(wind_speed_ms=0.0, gust_amp_ms=0.0),
                                    rotor_disk_area_m2=4*math.pi*0.72**2, arm_length_m=1.25, rotor_radius_m=0.72)
    R_eye = np.eye(3)
    for mat_name, d_mm, rho, eta in [('compound_2.5mm', 2.5e-3, 1800.0, 0.60), ('urea_2.0mm', 2.0e-3, 1320.0, 0.58)]:
        cfg = GranuleConfig(disc_R=0.20, eta=eta, v_exit_cv=0.15, alpha_deg=0.0, alpha_sigma_deg=5.0,
                            d_p_mean_m=d_mm, rho_fert=rho, drag_mode='schiller_naumann',
                            substep_dt=0.005, parcels_per_step=4000, use_downwash=True, seed=123)
        for H in [2.5, 3.5, 4.5, 5.5, 6.5, 8.0]:
            for rpm in [600, 700, 800, 900, 1000, 1100, 1200]:
                cloud = GranuleCloud3D(cfg)
                v_uav = np.array([5.0, 0.0, 0.0])
                pos_uav = np.array([0.0, 0.0, H])
                cloud.emit_from_uav(1.0, pos_uav + np.array([0, 0, -0.45]), v_uav, R_eye, float(rpm), n_parcels=4000)
                landed_y, landed_m = [], []
                for _ in range(40):
                    xy, mm = cloud.step(0.1, wind, pos_uav, v_uav, R_eye, 900.0, 0.0)
                    if len(mm):
                        landed_y.append(xy[:, 1])
                        landed_m.append(mm)
                    if cloud.n_airborne == 0:
                        break
                if not landed_y:
                    continue
                ys = np.concatenate(landed_y)
                ms = np.concatenate(landed_m)
                bins = np.arange(-15.0, 15.25, 0.25)
                hist, edges = np.histogram(ys, bins=bins, weights=ms)
                centers = 0.5 * (edges[:-1] + edges[1:])
                w_p80 = float(np.percentile(ys, 90) - np.percentile(ys, 10))
                w_p90 = float(np.percentile(ys, 95) - np.percentile(ys, 5))
                best_swath_cv25 = 2.0
                best_swath_cv30 = 2.0
                for S in np.arange(2.0, 13.5, 0.25):
                    eval_y = np.arange(-S/2, S/2, 0.25)
                    prof = np.zeros_like(eval_y)
                    for k in (-2, -1, 0, 1, 2):
                        prof += np.interp(eval_y - k * S, centers, hist, left=0.0, right=0.0)
                    mean_p = np.mean(prof)
                    cv = float(np.std(prof) / mean_p) if mean_p > 1e-12 else 9.9
                    if cv <= 0.25:
                        best_swath_cv25 = float(S)
                    if cv <= 0.30:
                        best_swath_cv30 = float(S)
                rows.append({
                    'material': mat_name, 'H_m': H, 'disc_rpm': rpm,
                    'w_p80_m': w_p80, 'w_p90_m': w_p90,
                    'swath_cv25_m': best_swath_cv25, 'swath_cv30_m': best_swath_cv30,
                })
    return pd.DataFrame(rows)


if __name__ == '__main__':
    print('=== 1. Loading Step 1A flight audit ===', flush=True)
    rdf = pd.read_parquet(OUT / 'channel_audit_flights.parquet')
    valid = rdf[rdf['dm_hopper_kg'].between(5, 120) & rdf['auger_on_int'].gt(50) & rdf['flow_on_kg'].gt(3)].copy()
    print(f'Valid calibration flights: {len(valid)} (accounts: {valid.account.nunique()})', flush=True)

    mass_results = []
    actuator_params = {}
    for (af, mode), g in valid.groupby(['drone_type', 'mode_grp']):
        g = g.sort_values(['account', 'work_date', 'fid']).copy()
        pred_auger_oof = np.zeros(len(g))
        pred_flow_oof = np.zeros(len(g))
        for f in range(5):
            tr = g[g['fold'] != f]
            te_mask = (g['fold'] == f).to_numpy()
            if len(tr) < 5 or te_mask.sum() == 0:
                continue
            ka = float(np.median(tr['dm_hopper_kg'] / tr['auger_on_int']))
            kf = float(np.median(tr['dm_hopper_kg'] / tr['flow_on_kg']))
            pred_auger_oof[te_mask] = g.loc[te_mask, 'auger_on_int'].to_numpy() * ka
            pred_flow_oof[te_mask] = g.loc[te_mask, 'flow_on_kg'].to_numpy() * kf

        g['k_auger_actual'] = g['dm_hopper_kg'] / g['auger_on_int']
        g['k_flow_actual'] = g['dm_hopper_kg'] / g['flow_on_kg']
        ka_prior = float(np.median(g['k_auger_actual']))
        kf_prior = float(np.median(g['k_flow_actual']))
        pred_auger_online = np.zeros(len(g))
        pred_flow_online = np.zeros(len(g))
        online_mask = np.zeros(len(g), dtype=bool)
        for (acc, wd), sub_idx in g.groupby(['account', 'work_date']).groups.items():
            locs = g.index.get_indexer(sub_idx)
            prev_ka, prev_kf = [], []
            for j, loc in enumerate(locs):
                ka_use = float(np.median(prev_ka)) if prev_ka else (pred_auger_oof[loc] / max(g.iloc[loc]['auger_on_int'], 1e-6))
                kf_use = float(np.median(prev_kf)) if prev_kf else (pred_flow_oof[loc] / max(g.iloc[loc]['flow_on_kg'], 1e-6))
                pred_auger_online[loc] = g.iloc[loc]['auger_on_int'] * ka_use
                pred_flow_online[loc] = g.iloc[loc]['flow_on_kg'] * kf_use
                if j >= 1:
                    online_mask[loc] = True
                prev_ka.append(float(g.iloc[loc]['k_auger_actual']))
                prev_kf.append(float(g.iloc[loc]['k_flow_actual']))

        y = g['dm_hopper_kg'].to_numpy()
        err_auger_oof = np.abs(pred_auger_oof - y)
        err_flow_oof = np.abs(pred_flow_oof - y)
        err_auger_on = np.abs(pred_auger_online - y)
        err_flow_on = np.abs(pred_flow_online - y)

        rec = {
            'drone_type': af, 'mode': mode, 'n_flights': len(g), 'n_accounts': int(g['account'].nunique()),
            'k_auger_med': ka_prior, 'k_flow_med': kf_prior,
            'auger_oof_mae_kg': float(np.mean(err_auger_oof)), 'auger_oof_medae_kg': float(np.median(err_auger_oof)),
            'auger_online_mae_kg': float(np.mean(err_auger_on[online_mask])) if online_mask.any() else np.nan,
            'auger_online_medae_kg': float(np.median(err_auger_on[online_mask])) if online_mask.any() else np.nan,
            'flow_oof_mae_kg': float(np.mean(err_flow_oof)), 'flow_oof_medae_kg': float(np.median(err_flow_oof)),
            'flow_online_mae_kg': float(np.mean(err_flow_on[online_mask])) if online_mask.any() else np.nan,
            'flow_online_medae_kg': float(np.median(err_flow_on[online_mask])) if online_mask.any() else np.nan,
            'n_online_subsequent': int(online_mask.sum()),
        }
        mass_results.append(rec)
        actuator_params[f'{af}_{mode}'] = {
            'k_auger_kg_s_per_rpm': ka_prior,
            'k_flow_scale': kf_prior,
            'speed_coupled_auger': bool(mode == 'auto'),
            'med_disc_rpm': float(g['med_disc_rpm'].median()),
            'med_auger_rpm': float(g['med_auger'].median()),
            'med_vxy_ms': float(g['med_vxy'].median()),
            'med_radar_h_m': float(g['med_radar_h'].median()),
            'med_swath_set_m': float(g['med_swath'].median()),
            'med_pass_dist_m': float(g['pass_dist_m'].median()),
        }

    mass_df = pd.DataFrame(mass_results)
    mass_df.to_csv(OUT / 'step1_mass_calibration.csv', index=False)
    print('\n=== Hopper Mass Calibration (Out-of-Account vs Causal Material-Adapted) ===')
    print(mass_df.to_string(index=False), flush=True)

    print('\n=== 2. Extracting electromechanical step transients & LiPo battery curves ===', flush=True)
    idx_df = pd.read_parquet(DB / 'flights_index.parquet', filters=[('op_bucket', '=', 'spread')])
    valid_rids = set(valid['rid'])
    sub_idx = idx_df[idx_df['rid'].isin(valid_rids)][['rid', 'parquet_shard']].merge(
        valid[['rid', 'fid', 'account', 'fold', 'drone_type', 'mode_grp']], on='rid'
    )
    sampled = sub_idx.groupby(['drone_type', 'mode_grp'], group_keys=False).apply(
        lambda x: x.sample(min(len(x), 1200), random_state=42)
    )
    tasks = []
    for shard, grp in sampled.groupby('parquet_shard'):
        md = {r.rid: {'fid': r.fid, 'account': r.account, 'fold': int(r.fold),
                      'drone_type': r.drone_type, 'mode_grp': r.mode_grp}
              for r in grp.itertuples()}
        tasks.append((shard, md))

    trans_all, soc_all = [], []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for tr, sr in ex.map(extract_transients_shard, tasks):
            trans_all.extend(tr)
            soc_all.extend(sr)

    tdf = pd.DataFrame(trans_all)
    sdf = pd.DataFrame(soc_all)
    print(f'Extracted {len(tdf)} clean step transients & {len(sdf)} SOC flights', flush=True)

    t_grid = np.arange(-5, 25) * 0.1
    trans_summary = []
    for (af, mode, edge), g in tdf.groupby(['drone_type', 'mode_grp', 'edge']):
        if len(g) < 10:
            continue
        is_rise = (edge == 'rise')
        t_pos = t_grid[5:]
        y_f = g[[f'f{k}' for k in range(5, 30)]].median().to_numpy()
        y_a = g[[f'a{k}' for k in range(5, 30)]].median().to_numpy()
        y_d = g[[f'd{k}' for k in range(5, 30)]].median().to_numpy()
        fit_f = fit_first_order_deadtime(t_pos, y_f, is_rise)
        fit_a = fit_first_order_deadtime(t_pos, y_a, is_rise)
        fit_d = fit_first_order_deadtime(t_pos, y_d, is_rise) if np.isfinite(y_d).all() else None
        trans_summary.append({
            'drone_type': af, 'mode': mode, 'edge': edge, 'n_events': len(g),
            'flow_dead_s': fit_f['dead_time_s'], 'flow_tau_s': fit_f['tau_s'], 'flow_rmse': fit_f['rmse'],
            'auger_dead_s': fit_a['dead_time_s'], 'auger_tau_s': fit_a['tau_s'], 'auger_rmse': fit_a['rmse'],
            'disc_dead_s': fit_d['dead_time_s'] if fit_d else np.nan,
            'disc_tau_s': fit_d['tau_s'] if fit_d else np.nan,
            'disc_rmse': fit_d['rmse'] if fit_d else np.nan,
        })
        key = f'{af}_{mode}'
        if key in actuator_params:
            actuator_params[key][f'{edge}_flow'] = fit_f
            actuator_params[key][f'{edge}_auger'] = fit_a
            if fit_d:
                actuator_params[key][f'{edge}_disc'] = fit_d

    tr_df = pd.DataFrame(trans_summary)
    tr_df.to_csv(OUT / 'step1_actuator_transients.csv', index=False)
    print('\n=== Electromechanical Step-Response Parameters (Dead-time + 1st-order tau) ===')
    print(tr_df.to_string(index=False), flush=True)

    soc_summary = []
    for af, g in sdf.groupby('drone_type'):
        X = g[['f_ind_hov', 'f_ind_fwd', 'f_climb', 'f_para', 'f_dur', 'f_act']].to_numpy()
        y = g['dsoc'].to_numpy()
        pred_oof = np.zeros(len(g))
        for f in range(5):
            tr = (g['fold'] != f).to_numpy()
            te = (g['fold'] == f).to_numpy()
            if tr.sum() < 10 or te.sum() == 0:
                continue
            coef, _ = nnls(X[tr], y[tr])
            pred_oof[te] = X[te] @ coef
        coef_all, _ = nnls(X, y)
        ss_res = float(np.sum((y - pred_oof) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-9)
        mae = float(np.mean(np.abs(y - pred_oof)))
        soc_summary.append({
            'drone_type': af, 'n_flights': len(g), 'dsoc_med_pct': float(np.median(y)),
            'oof_r2': r2, 'oof_mae_pp': mae,
            'c_ind_hov': float(coef_all[0]), 'c_ind_fwd': float(coef_all[1]),
            'c_climb': float(coef_all[2]), 'c_para': float(coef_all[3]),
            'c_dur': float(coef_all[4]), 'c_act': float(coef_all[5]),
        })
        for mode in ('auto', 'manual'):
            k = f'{af}_{mode}'
            if k in actuator_params:
                actuator_params[k]['soc_model_coefs'] = [float(c) for c in coef_all]
    soc_df = pd.DataFrame(soc_summary)
    soc_df.to_csv(OUT / 'step1_battery_soc_calibration.csv', index=False)
    print('\n=== Battery SOC Drop Calibration (Out-of-Account 5-Fold CV) ===')
    print(soc_df.to_string(index=False), flush=True)

    print('\n=== 3. Computing 3D Ballistic Swath Grid vs Empirical Pass Spacing ===', flush=True)
    sw_grid = compute_ballistic_swath_table()
    sw_grid.to_csv(OUT / 'step1_ballistic_swath_grid.csv', index=False)

    sub_mat = sw_grid[sw_grid['material'] == 'compound_2.5mm']
    interp_cv25 = LinearNDInterpolator(sub_mat[['H_m', 'disc_rpm']].to_numpy(), sub_mat['swath_cv25_m'].to_numpy())
    interp_cv30 = LinearNDInterpolator(sub_mat[['H_m', 'disc_rpm']].to_numpy(), sub_mat['swath_cv30_m'].to_numpy())
    interp_p80 = LinearNDInterpolator(sub_mat[['H_m', 'disc_rpm']].to_numpy(), sub_mat['w_p80_m'].to_numpy())

    sw_comp = []
    valid_sp = valid[valid['pass_dist_m'].between(2.0, 14.0) & valid['med_disc_rpm'].between(400, 1300) & valid['med_radar_h'].between(1.5, 12.0)].copy()
    valid_sp['H_clip'] = valid_sp['med_radar_h'].clip(2.5, 8.0)
    valid_sp['rpm_clip'] = valid_sp['med_disc_rpm'].clip(600, 1200)
    valid_sp['phys_swath_cv25'] = interp_cv25(valid_sp[['H_clip', 'rpm_clip']].to_numpy())
    valid_sp['phys_swath_cv30'] = interp_cv30(valid_sp[['H_clip', 'rpm_clip']].to_numpy())
    valid_sp['phys_w_p80'] = interp_p80(valid_sp[['H_clip', 'rpm_clip']].to_numpy())
    for (af, mode), g in valid_sp.groupby(['drone_type', 'mode_grp']):
        sw_comp.append({
            'drone_type': af, 'mode': mode, 'n_flights': len(g),
            'med_H_m': float(g['med_radar_h'].median()),
            'med_disc_rpm': float(g['med_disc_rpm'].median()),
            'med_swath_set_m': float(g['med_swath'].median()),
            'obs_pass_dist_m': float(g['pass_dist_m'].median()),
            'phys_swath_cv25_m': float(g['phys_swath_cv25'].median()),
            'phys_swath_cv30_m': float(g['phys_swath_cv30'].median()),
            'phys_w_p80_m': float(g['phys_w_p80'].median()),
            'err_obs_vs_phys_cv25_m': float(np.median(np.abs(g['pass_dist_m'] - g['phys_swath_cv25']))),
            'err_obs_vs_set_m': float(np.median(np.abs(g['pass_dist_m'] - g['med_swath']))),
        })
    sw_comp_df = pd.DataFrame(sw_comp)
    sw_comp_df.to_csv(OUT / 'step1_swath_physics_vs_obs.csv', index=False)
    print('\n=== Ballistic Physics Swath vs Empirical Pass Spacing (Auto & Manual) ===')
    print(sw_comp_df.to_string(index=False), flush=True)

    (OUT / 'actuator_params_v3.json').write_text(json.dumps(actuator_params, indent=2, ensure_ascii=False))
    print('\nSaved /data/agri_mujoco_sim/spread_v3/out/actuator_params_v3.json', flush=True)
