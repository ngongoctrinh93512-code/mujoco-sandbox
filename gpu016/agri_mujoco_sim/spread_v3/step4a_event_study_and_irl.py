#!/usr/bin/env python3
"""Step 4A: Model-Free Bund Event Study + Split-Mode Structural IRL (Zero Actuator Leakage!)
Across ALL 10Hz spreading flights overlapping JL1 z18 mix_pseudo/step1500 prediction blocks.

Part 1 (Model-Free): Raw medians & IQRs of (gate_on, vxy, radar_h, disc_rpm, auger, flow)
    binned by exact distance to nearest bund pixel (0-1m, 1-2m, 2-4m, 4-6m, 6-10m, >10m),
    separately for Auto vs Manual across T100S / T70P / T60.
Part 2 (Auto Mode — Ex-Ante Planning Adaptation): Structural regression / binned means of
    chosen flight parameters (swath, pass_dist, disc_rpm, height, speed, dose) vs real field
    bund share lambda_bund across unseen accounts & devices.
Part 3 (Manual & Auto — Causal Joint Micro-Control Structural IRL):
    MaxEnt structural utility over joint operating action (gate x speed_bin x height_bin x disc_bin)
    using physically computed expected (crop_delivery, bund_waste, miss_risk, time_cost, switch_cost)
    from strictly causal states + local forward bund map (NO current actuator leakage!).
    Reports 5-fold out-of-account CV log-loss, action accuracy, and per-device structural weights.
"""
import os, sys, json, math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import rasterio
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

DB = Path('/data/dji_agras_db_20261219/tables')
JL1 = Path('/data/jl1_nanping_jiangxi_spreading_z18_20261022')
OUT = Path('/data/agri_mujoco_sim/spread_v3/out')
N_WORKERS = int(os.getenv('N_WORKERS', '32'))
ORIGIN_SHIFT = math.pi * 6378137.0
WGS84_A = 6378137.0

def latlon_to_3857(lat, lon):
    mx = lon * ORIGIN_SHIFT / 180.0
    my = np.log(np.tan((90.0 + lat) * math.pi / 360.0)) * WGS84_A
    return mx, my

def process_block_flights(args):
    block_id, frows = args
    tif_path = JL1 / 'predictions' / block_id / 'ridge_new_labels_t040.tif'
    if not tif_path.exists():
        return [], [], []
    with rasterio.open(tif_path) as src:
        lbl = src.read(1)
        tf = src.transform
        res_m = abs(tf.a)  # ~0.597m in EPSG:3857; multiply by cos(lat) for ground meters
        inv_tf = ~tf
        ny, nx = lbl.shape

    valid_mask = (lbl != 255)
    is_bund = (lbl == 1)
    is_road = (lbl == 2)
    if is_bund.sum() < 20:
        return [], [], []

    # Precompute Euclidean distance (in pixels) to nearest bund/road pixel for the entire block
    dist_bund_px = distance_transform_edt(~(is_bund | is_road)).astype(np.float32)

    event_rows = []
    flight_plan_rows = []
    irl_samples = []

    # Group flights by parquet_shard to minimize parquet reads
    by_shard = {}
    for r in frows:
        by_shard.setdefault(r['parquet_shard'], []).append(r)

    for shard_rel, srows in by_shard.items():
        rids = [r['rid'] for r in srows]
        meta_map = {r['rid']: r for r in srows}
        df = pq.read_table(
            DB / shard_rel,
            filters=[('rid', 'in', rids)],
            columns=['rid', 't_s', 'lat', 'lon', 'vxy', 'vx', 'vy', 'radar_alt_m', 'rel_h_m',
                     'swath_m', 'spread_on', 'spread_rate', 'spread_valve', 'disc_rpm', 'hopper_g']
        ).to_pandas()

        for rid, g in df.groupby('rid', sort=False):
            m = meta_map[rid]
            g = g.sort_values('t_s')
            lat = g['lat'].to_numpy(float)
            lon = g['lon'].to_numpy(float)
            ok = np.isfinite(lat) & np.isfinite(lon) & (lat > 18) & (lon > 73)
            if ok.sum() < 100:
                continue
            cos_lat = math.cos(math.radians(float(np.median(lat[ok]))))
            px_m = res_m * cos_lat  # exact ground meters per pixel (~0.52m at 28 deg N)

            mx, my = latlon_to_3857(lat, lon)
            col_f, row_f = inv_tf * (mx, my)
            col = np.rint(col_f).astype(np.int32)
            row = np.rint(row_f).astype(np.int32)
            in_b = ok & (col >= 12) & (col < nx - 12) & (row >= 12) & (row < ny - 12)
            if in_b.sum() < 80:
                continue

            # Sample bund state & distance at aircraft position AND 4m ahead along velocity vector
            vx = np.nan_to_num(g['vx'].to_numpy(float), nan=0.0)
            vy = np.nan_to_num(g['vy'].to_numpy(float), nan=0.0)
            vxy = np.nan_to_num(g['vxy'].to_numpy(float), nan=0.0)
            # Heading unit vector (note vx/vy in DB: check magnitude)
            spd = np.hypot(vx, vy)
            ux = np.where(spd > 0.5, vy / np.maximum(spd, 1e-6), 0.0)  # East
            uy = np.where(spd > 0.5, vx / np.maximum(spd, 1e-6), 0.0)  # North
            # Ahead +5m and +10m in pixel coords
            d_px5 = 5.0 / px_m
            col_a5 = np.clip(np.rint(col_f + ux * d_px5).astype(np.int32), 0, nx - 1)
            row_a5 = np.clip(np.rint(row_f - uy * d_px5).astype(np.int32), 0, ny - 1)

            c_cl = np.clip(col, 0, nx - 1)
            r_cl = np.clip(row, 0, ny - 1)
            v_px = in_b & valid_mask[r_cl, c_cl]
            if v_px.sum() < 60:
                continue

            d_bund_m = dist_bund_px[r_cl, c_cl] * px_m
            d_ahead_m = dist_bund_px[row_a5, col_a5] * px_m
            on_bund = (is_bund[r_cl, c_cl] | is_road[r_cl, c_cl])
            ahead_bund = (is_bund[row_a5, col_a5] | is_road[row_a5, col_a5])

            on = (g['spread_on'].to_numpy(float) == 1.0)
            rad_h = g['radar_alt_m'].to_numpy(float)
            disc = g['spread_rate'].to_numpy(float)
            auger = g['spread_valve'].to_numpy(float)
            flow = g['disc_rpm'].to_numpy(float) * 0.001
            hop = g['hopper_g'].to_numpy(float) * 0.001
            sw = g['swath_m'].to_numpy(float)

            # Local bund density in a 7x7 pixel (~3.6m x 3.6m) vs 15x15 (~7.8m x 7.8m) window at subsampled frames
            idx_v = np.flatnonzero(v_px & (vxy > 0.5))
            if len(idx_v) < 40:
                continue

            # Flight-level real bund share along active working footprint
            idx_on = np.flatnonzero(v_px & on)
            if len(idx_on) >= 30:
                bund_frac_track = float(on_bund[idx_on].mean())
                # Local 11x11 (~5.7m) swath-band bund share around active track
                b_swath = []
                for k in idx_on[::5]:
                    rk, ck = r_cl[k], c_cl[k]
                    patch = lbl[rk-5:rk+6, ck-5:ck+6]
                    vp = (patch != 255)
                    if vp.sum() > 20:
                        b_swath.append(float(((patch == 1) | (patch == 2))[vp].mean()))
                lambda_bund = float(np.mean(b_swath)) if b_swath else bund_frac_track
                hop_clean = hop[np.isfinite(hop)]
                dm_hop = float(np.median(hop_clean[:10]) - np.median(hop_clean[-10:])) if len(hop_clean) >= 30 else np.nan
                flight_plan_rows.append({
                    'fid': m['fid'], 'account': m['account'], 'device': m['device'], 'fold': m['fold'],
                    'drone_type': m['drone_type'], 'mode_grp': m['mode_grp'], 'prov': m['prov'],
                    'lambda_bund': lambda_bund, 'bund_frac_track': bund_frac_track,
                    'med_swath_set': float(np.nanmedian(sw[idx_on])) if np.isfinite(sw[idx_on]).any() else np.nan,
                    'obs_pass_dist': float(m['distance']) if pd.notna(m['distance']) else np.nan,
                    'med_disc_rpm': float(np.nanmedian(disc[idx_on])) if np.isfinite(disc[idx_on]).any() else np.nan,
                    'med_auger': float(np.nanmedian(auger[idx_on])) if np.isfinite(auger[idx_on]).any() else np.nan,
                    'med_vxy': float(np.nanmedian(vxy[idx_on])) if np.isfinite(vxy[idx_on]).any() else np.nan,
                    'med_radar_h': float(np.nanmedian(rad_h[idx_on])) if np.isfinite(rad_h[idx_on]).any() else np.nan,
                    'med_flow': float(np.nanmedian(flow[idx_on])) if np.isfinite(flow[idx_on]).any() else np.nan,
                    'on_frac': float(on[v_px].mean()),
                    'dm_hop_kg': dm_hop,
                })

            # Part 1: Model-free event-study observations (every 5th frame = 0.5s)
            for k in idx_v[::5]:
                db = float(d_bund_m[k])
                if db < 1.0:
                    b_bin = '0_0-1m(on_bund)'
                elif db < 2.0:
                    b_bin = '1_1-2m'
                elif db < 4.0:
                    b_bin = '2_2-4m'
                elif db < 6.0:
                    b_bin = '3_4-6m'
                elif db < 10.0:
                    b_bin = '4_6-10m'
                else:
                    b_bin = '5_>10m(interior)'
                event_rows.append((
                    m['drone_type'], m['mode_grp'], b_bin,
                    int(on[k]),
                    float(vxy[k]),
                    float(rad_h[k]) if np.isfinite(rad_h[k]) and 0.5 < rad_h[k] < 20 else np.nan,
                    float(disc[k]) if np.isfinite(disc[k]) and disc[k] > 50 else np.nan,
                    float(auger[k]) if np.isfinite(auger[k]) and auger[k] > 0 else np.nan,
                    float(flow[k]) if np.isfinite(flow[k]) and flow[k] >= 0 else np.nan,
                ))

            # Part 3: Strictly CAUSAL decision points for Structural Joint Micro-Control IRL (1 Hz = every 10 frames)
            # State at t-1 (10 frames earlier) -> Action chosen at t! ZERO current-frame actuator leakage!
            t_arr = g['t_s'].to_numpy(float)
            t0 = t_arr[0]
            for k in range(20, len(g) - 10, 10):
                if not v_px[k] or not v_px[k - 10]:
                    continue
                if vxy[k - 10] < 0.3 and vxy[k] < 0.3:
                    continue
                # Local bund fractions in narrow (5x5 ~2.6m) vs wide (13x13 ~6.8m) footprint around pos[k]
                rk, ck = r_cl[k], c_cl[k]
                p_narrow = lbl[rk-2:rk+3, ck-2:ck+3]
                p_wide = lbl[rk-6:rk+7, ck-6:ck+7]
                vn = (p_narrow != 255)
                vw = (p_wide != 255)
                if vn.sum() < 10 or vw.sum() < 50:
                    continue
                bund_narrow = float(((p_narrow == 1) | (p_narrow == 2))[vn].mean())
                bund_wide = float(((p_wide == 1) | (p_wide == 2))[vw].mean())
                # Ahead 5m bund density (5x5 patch)
                ra, ca = int(np.clip(row_a5[k], 3, ny - 4)), int(np.clip(col_a5[k], 3, nx - 4))
                p_ahead = lbl[ra-2:ra+3, ca-2:ca+3]
                va = (p_ahead != 255)
                bund_ahead = float(((p_ahead == 1) | (p_ahead == 2))[va].mean()) if va.sum() >= 10 else bund_narrow

                # Causal heading turn rate between t-2s and t-1s
                v1 = np.array([vy[k-10], vx[k-10]])
                v0 = np.array([vy[k-20], vx[k-20]])
                n1, n0 = np.linalg.norm(v1), np.linalg.norm(v0)
                if n1 > 0.5 and n0 > 0.5:
                    cos_t = float(np.clip(np.dot(v1, v0) / (n1 * n0), -1.0, 1.0))
                    turn_rad = math.acos(cos_t)
                else:
                    turn_rad = 0.0

                # Observed joint action at frame k (discrete operating regime!)
                # 0: OFF (gate=0)
                # 1: ON + TIGHT/CAUTIOUS (slow/low/narrow throw: disc<=800 or v<=5.0)
                # 2: ON + STANDARD/WIDE (fast/wide throw: disc>800 and v>5.0)
                if not on[k]:
                    act = 0
                else:
                    is_tight = (np.isfinite(disc[k]) and disc[k] <= 800.0) or (vxy[k] <= 5.0)
                    act = 1 if is_tight else 2

                # Previous action at k-10 (strictly causal!)
                if not on[k - 10]:
                    prev_act = 0
                else:
                    prev_act = 1 if ((np.isfinite(disc[k-10]) and disc[k-10] <= 800.0) or (vxy[k-10] <= 5.0)) else 2

                irl_samples.append((
                    m['account'], m['device'] if pd.notna(m['device']) else m['account'],
                    int(m['fold']), m['drone_type'], m['mode_grp'],
                    act, prev_act,
                    bund_narrow, bund_wide, bund_ahead,
                    float(d_bund_m[k]), float(turn_rad),
                    float(vxy[k - 10]),
                    float(hop[k - 10]) if np.isfinite(hop[k - 10]) else 30.0,
                    float(t_arr[k] - t0),
                ))

    return event_rows, flight_plan_rows, irl_samples


def fit_structural_maxent_irl(df_irl):
    """Fit physically-structured 3-action MaxEnt IRL (OFF / TIGHT-ON / WIDE-ON)
    where utility features are physically computed expected outcomes per action:
      u(s, a) = theta_crop * E[crop_delivered]
              - theta_bund * E[bund_waste]
              - theta_time * E[time_cost]
              - theta_turn * turn_penalty_if_on
              - theta_switch * I(a != prev_a)
              + bias_a
    Strictly causal (uses ONLY t-1 state + local bund geometry, ZERO current actuator leakage!).
    """
    n = len(df_irl)
    y = df_irl['act'].to_numpy(np.int32)
    prev = df_irl['prev_act'].to_numpy(np.int32)
    bn = df_irl['bund_narrow'].to_numpy(float)  # bund fraction in tight ~2.6m cone
    bw = df_irl['bund_wide'].to_numpy(float)    # bund fraction in wide ~6.8m cone
    ba = df_irl['bund_ahead'].to_numpy(float)
    turn = df_irl['turn_rad'].to_numpy(float)
    hop = np.clip(df_irl['prev_hop'].to_numpy(float), 0.0, 90.0) / 50.0

    # Construct physical feature tensor Phi(s, a) of shape (N, 3, K)
    # Actions: 0=OFF, 1=TIGHT_ON (narrow throw ~5.5m, slow ~4.2m/s), 2=WIDE_ON (wide throw ~8m, fast ~7.5m/s)
    # Expected crop coverage rate per second:
    crop_0 = np.zeros(n)
    crop_1 = (1.0 - bn) * 0.65
    crop_2 = (1.0 - bw) * 1.00
    # Expected bund waste rate (kg-normalized) — WIDE throws further onto nearby bunds!
    bund_0 = np.zeros(n)
    bund_1 = 0.65 * (0.7 * bn + 0.3 * ba)
    bund_2 = 1.25 * (0.5 * bw + 0.5 * ba)
    # Expected time / productivity penalty (OFF=slowest progress, TIGHT=medium, WIDE=fastest!)
    time_0 = np.ones(n) * 1.0
    time_1 = np.ones(n) * 0.45
    time_2 = np.zeros(n)
    # Turning while spreading penalty
    turn_0 = np.zeros(n)
    turn_1 = turn * 0.7
    turn_2 = turn * 1.2
    # Switching cost I(a != prev)
    sw_0 = (prev != 0).astype(float)
    sw_1 = (prev != 1).astype(float)
    sw_2 = (prev != 2).astype(float)
    # Mode intercepts (for a=1, a=2 relative to a=0) + low-hopper effect
    b1_0, b1_1, b1_2 = np.zeros(n), np.ones(n), np.zeros(n)
    b2_0, b2_1, b2_2 = np.zeros(n), np.zeros(n), np.ones(n)
    h_0, h_1, h_2 = np.zeros(n), hop, hop

    # Features: [crop_deliv, -bund_waste, -time_cost, -turn_cost, -switch_cost, bias_tight, bias_wide, hopper_on]
    Phi = np.stack([
        np.stack([crop_0, -bund_0, -time_0, -turn_0, -sw_0, b1_0, b2_0, h_0], axis=1),
        np.stack([crop_1, -bund_1, -time_1, -turn_1, -sw_1, b1_1, b2_1, h_1], axis=1),
        np.stack([crop_2, -bund_2, -time_2, -turn_2, -sw_2, b1_2, b2_2, h_2], axis=1),
    ], axis=1)  # (N, 3, 8)
    feat_names = ['theta_crop', 'theta_bund_aversion', 'theta_time_cost', 'theta_turn_aversion',
                  'theta_switch_cost', 'bias_tight', 'bias_wide', 'theta_hopper']

    def fit_w(Phi_tr, y_tr, reg=1e-4, use_bund=True):
        P = Phi_tr.copy()
        if not use_bund:
            P[:, :, 0] = np.where(P[:, :, 5] > 0.5, 0.65, np.where(P[:, :, 6] > 0.5, 1.0, 0.0))
            P[:, :, 1] = 0.0
        N_tr, A, K = P.shape
        def fg(w):
            u = np.einsum('nak,k->na', P, w)
            u_max = np.max(u, axis=1, keepdims=True)
            eu = np.exp(u - u_max)
            pr = eu / np.sum(eu, axis=1, keepdims=True)
            nll = -np.mean(np.log(np.clip(pr[np.arange(N_tr), y_tr], 1e-12, 1.0))) + 0.5 * reg * float(np.sum(w ** 2))
            diff = pr.copy()
            diff[np.arange(N_tr), y_tr] -= 1.0
            grad = np.einsum('na,nak->k', diff, P) / N_tr + reg * w
            return nll, grad
        res = minimize(fg, np.zeros(K), jac=True, method='L-BFGS-B', options={'maxiter': 400})
        return res.x

    def eval_w(Phi_te, y_te, w, use_bund=True):
        P = Phi_te.copy()
        if not use_bund:
            P[:, :, 0] = np.where(P[:, :, 5] > 0.5, 0.65, np.where(P[:, :, 6] > 0.5, 1.0, 0.0))
            P[:, :, 1] = 0.0
        u = np.einsum('nak,k->na', P, w)
        u_max = np.max(u, axis=1, keepdims=True)
        eu = np.exp(u - u_max)
        pr = eu / np.sum(eu, axis=1, keepdims=True)
        nll = -float(np.mean(np.log(np.clip(pr[np.arange(len(y_te)), y_te], 1e-12, 1.0))))
        acc = float(np.mean(np.argmax(pr, axis=1) == y_te))
        return nll, acc, pr

    # 5-fold out-of-account CV: compare No-Bund vs With-Bund structural IRL
    folds = df_irl['fold'].to_numpy()
    nll_no_list, nll_yes_list, acc_no_list, acc_yes_list = [], [], [], []
    for f in range(5):
        tr = (folds != f)
        te = (folds == f)
        if tr.sum() < 200 or te.sum() < 50:
            continue
        w_no = fit_w(Phi[tr], y[tr], use_bund=False)
        w_yes = fit_w(Phi[tr], y[tr], use_bund=True)
        nl0, ac0, _ = eval_w(Phi[te], y[te], w_no, use_bund=False)
        nl1, ac1, _ = eval_w(Phi[te], y[te], w_yes, use_bund=True)
        nll_no_list.append(nl0); nll_yes_list.append(nl1)
        acc_no_list.append(ac0); acc_yes_list.append(ac1)

    w_full = fit_w(Phi, y, use_bund=True)
    return {
        'n_decisions': n,
        'n_accounts': int(df_irl['account'].nunique()),
        'n_devices': int(df_irl['device'].nunique()),
        'oof_nll_no_bund': float(np.mean(nll_no_list)),
        'oof_nll_with_bund': float(np.mean(nll_yes_list)),
        'oof_nll_gain': float(np.mean(nll_no_list) - np.mean(nll_yes_list)),
        'oof_acc_no_bund': float(np.mean(acc_no_list)),
        'oof_acc_with_bund': float(np.mean(acc_yes_list)),
        'weights': dict(zip(feat_names, [float(v) for v in w_full])),
        'mrs_bund_over_time': float(w_full[1] / max(abs(w_full[2]), 1e-4)),
    }, Phi, y, feat_names


if __name__ == '__main__':
    mdf = pd.read_parquet(OUT / 'jl1_matched_spread_flights.parquet')
    sub = mdf[mdf['drone_type'].isin(['T100S', 'T70P', 'T60']) & mdf['mode_grp'].isin(['auto', 'manual']) & (mdf['jl1_cov'] >= 0.85)].copy()
    # Sample balanced large corpus: up to 1800 Auto + 1800 Manual flights spread across ALL devices & blocks!
    auto_s = sub[sub['mode_grp'] == 'auto'].groupby('device', group_keys=False).apply(lambda g: g.sample(min(len(g), 25), random_state=42))
    if len(auto_s) > 1800:
        auto_s = auto_s.sample(1800, random_state=42)
    man_s = sub[sub['mode_grp'] == 'manual'].groupby('device', group_keys=False).apply(lambda g: g.sample(min(len(g), 60), random_state=42))
    if len(man_s) > 1800:
        man_s = man_s.sample(1800, random_state=42)
    corpus = pd.concat([auto_s, man_s], ignore_index=True)
    print(f'Analyzing {len(corpus)} flights ({len(auto_s)} auto, {len(man_s)} manual) across {corpus.device.nunique()} devices & {corpus.block_id.nunique()} JL1 blocks...', flush=True)

    tasks = [(bid, grp.to_dict('records')) for bid, grp in corpus.groupby('block_id')]
    ev_all, pl_all, irl_all = [], [], []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for ev, pl, ir in ex.map(process_block_flights, tasks):
            ev_all.extend(ev)
            pl_all.extend(pl)
            irl_all.extend(ir)

    print(f'Collected: {len(ev_all)} event-study frames | {len(pl_all)} flight plans | {len(irl_all)} causal IRL decisions', flush=True)

    # --- PART 1: Model-Free Bund Event Study ---
    ev_df = pd.DataFrame(ev_all, columns=['drone_type', 'mode_grp', 'dist_bin', 'on', 'vxy', 'radar_h', 'disc_rpm', 'auger', 'flow_kgs'])
    ev_summ = ev_df.groupby(['mode_grp', 'dist_bin']).agg(
        n_frames=('on', 'count'),
        gate_on_pct=('on', lambda s: s.mean() * 100.0),
        vxy_med=('vxy', 'median'),
        radar_h_med=('radar_h', 'median'),
        disc_rpm_med=('disc_rpm', 'median'),
        auger_med=('auger', 'median'),
        flow_med=('flow_kgs', 'median'),
    ).reset_index()
    ev_summ.to_csv(OUT / 'step4_bund_event_study_raw.csv', index=False)
    print('\n=== PART 1: Model-Free Bund Distance Event Study (Raw Medians, Auto vs Manual) ===')
    print(ev_summ.to_string(index=False), flush=True)

    # Also split by Airframe x Mode
    ev_af = ev_df.groupby(['drone_type', 'mode_grp', 'dist_bin']).agg(
        n=('on', 'count'), gate_on_pct=('on', lambda s: s.mean() * 100.0),
        vxy_med=('vxy', 'median'), radar_h_med=('radar_h', 'median'),
        disc_rpm_med=('disc_rpm', 'median'), auger_med=('auger', 'median'),
    ).reset_index()
    ev_af.to_csv(OUT / 'step4_bund_event_study_by_airframe.csv', index=False)

    # --- PART 2: Ex-Ante Planning Adaptation vs Real Field Bund Share (lambda_bund) ---
    pl_df = pd.DataFrame(pl_all)
    pl_df.to_parquet(OUT / 'step4_flight_planning_bunds.parquet', index=False)
    pl_df['bund_q'] = pd.qcut(pl_df['lambda_bund'], 4, labels=['Q1_LowBund', 'Q2', 'Q3', 'Q4_HighBund'])
    pl_summ = pl_df.groupby(['mode_grp', 'bund_q'], observed=False).agg(
        n_flights=('fid', 'count'),
        lambda_bund_pct=('lambda_bund', lambda s: s.median() * 100.0),
        swath_set_med=('med_swath_set', 'median'),
        pass_dist_med=('obs_pass_dist', 'median'),
        disc_rpm_med=('med_disc_rpm', 'median'),
        radar_h_med=('med_radar_h', 'median'),
        vxy_med=('med_vxy', 'median'),
        auger_med=('med_auger', 'median'),
        on_frac_pct=('on_frac', lambda s: s.median() * 100.0),
    ).reset_index()
    pl_summ.to_csv(OUT / 'step4_ex_ante_adaptation_by_bund_quartile.csv', index=False)
    print('\n=== PART 2: Ex-Ante Parameter Adaptation Across Field Bund Share Quartiles ===')
    print(pl_summ.to_string(index=False), flush=True)

    # --- PART 3: Split-Mode Causal Joint Micro-Control Structural IRL ---
    irl_df = pd.DataFrame(irl_all, columns=[
        'account', 'device', 'fold', 'drone_type', 'mode_grp',
        'act', 'prev_act', 'bund_narrow', 'bund_wide', 'bund_ahead',
        'd_bund_m', 'turn_rad', 'prev_vxy', 'prev_hop', 'elapsed_s'
    ])
    irl_summary = {}
    per_device_rows = []
    for mode in ['auto', 'manual']:
        sub_i = irl_df[irl_df['mode_grp'] == mode].reset_index(drop=True)
        res_m, Phi_m, y_m, fnames = fit_structural_maxent_irl(sub_i)
        irl_summary[mode] = res_m
        print(f"\n=== PART 3: Structural Joint Micro-Control IRL ({mode.upper()}) ===")
        print(json.dumps(res_m, indent=2, ensure_ascii=False), flush=True)

        # Per-device structural heterogeneity (devices with >= 150 decision points)
        w_pop = np.array([res_m['weights'][k] for k in fnames])
        for dev, g_idx in sub_i.groupby('device').groups.items():
            if len(g_idx) < 150:
                continue
            locs = sub_i.index.get_indexer(g_idx)
            P_d = Phi_m[locs]
            y_d = y_m[locs]
            # MAP regularized toward population structural prior (empirical Bayes shrinkage!)
            def fg_d(w):
                u = np.einsum('nak,k->na', P_d, w)
                u_max = np.max(u, axis=1, keepdims=True)
                eu = np.exp(u - u_max)
                pr = eu / np.sum(eu, axis=1, keepdims=True)
                reg = 2.0 / len(locs)
                nll = -np.mean(np.log(np.clip(pr[np.arange(len(locs)), y_d], 1e-12, 1.0))) + 0.5 * reg * float(np.sum((w - w_pop) ** 2))
                diff = pr.copy()
                diff[np.arange(len(locs)), y_d] -= 1.0
                grad = np.einsum('na,nak->k', diff, P_d) / len(locs) + reg * (w - w_pop)
                return nll, grad
            r_d = minimize(fg_d, w_pop, jac=True, method='L-BFGS-B', options={'maxiter': 200})
            wd = r_d.x
            rec_d = {'mode': mode, 'device': dev, 'n_decisions': len(locs),
                     'tight_share': float((y_d == 1).mean()), 'wide_share': float((y_d == 2).mean()),
                     'off_share': float((y_d == 0).mean())}
            for fn, val in zip(fnames, wd):
                rec_d[fn] = float(val)
            per_device_rows.append(rec_d)

    (OUT / 'step4_structural_irl_summary.json').write_text(json.dumps(irl_summary, indent=2, ensure_ascii=False))
    dev_df = pd.DataFrame(per_device_rows)
    dev_df.to_csv(OUT / 'step4_per_device_structural_irl.csv', index=False)
    print(f'\nSaved per-device structural IRL weights for {len(dev_df)} device-mode groups!', flush=True)
