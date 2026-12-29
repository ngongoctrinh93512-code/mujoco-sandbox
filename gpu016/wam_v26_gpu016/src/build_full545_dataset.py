#!/usr/bin/env python3
"""Build Full 545/545 Continuous v2.6 Dataset (/data/wam_v26_gpu016/data/full_545_v26).
Reuses all 477 already-encoded Wan2.2-VAE 5-step causal latents via symlink (zero duplicate GPU work),
enforces strict future-date zero-overlap split, and logs SHA-256 dataset provenance.
"""
from __future__ import annotations
import hashlib, json, os, sys
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import pandas as pd

sys.path.insert(0, '/data/wam_v26_gpu016/src')
from build_pilot50_dataset import (
    FLIGHTS_DIR, INDEX_PARQUET, STRIDE_10HZ, HIST_FRAMES, FUT_FRAMES, SAMPLE_STEP_10HZ,
    _safe, extract_onboard_state_20d_from_row, extract_action_tokens_16x7,
)

OUT_DIR = Path('/data/wam_v26_gpu016/data/full_545_v26')
LAT_DIR = OUT_DIR / 'latents_5t'
PREV_LAT_DIR = Path('/data/wam_v26_gpu016/data/full_v26/latents_5t')
PILOT_LAT_DIR = Path('/data/wam_v26_gpu016/data/pilot_50/latents_5t')

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for ch in iter(lambda: f.read(1 << 20), b''):
            h.update(ch)
    return h.hexdigest()

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LAT_DIR.mkdir(parents=True, exist_ok=True)

    # Symlink already-encoded 5-step causal latents (resolve symlinks to real target files so Docker /wam paths work!)
    n_linked = 0
    for src_dir in (PREV_LAT_DIR, PILOT_LAT_DIR):
        if src_dir.is_dir():
            for pt in sorted(src_dir.glob('*.pt')):
                dst = LAT_DIR / pt.name
                if not dst.exists():
                    real_src = pt.resolve()
                    # Use relative symlink inside /data/wam_v26_gpu016/data so both host and /wam container resolve cleanly!
                    rel = os.path.relpath(str(real_src), str(LAT_DIR))
                    os.symlink(rel, str(dst))
                    n_linked += 1

    idx_df = pd.read_parquet(INDEX_PARQUET)
    by_rid = {str(r['rid']): r for _, r in idx_df.iterrows()}

    done_dirs = sorted([
        p for p in FLIGHTS_DIR.iterdir()
        if (p / 'done.json').is_file()
        and (p / 'forward_10hz.mp4').is_file()
        and (p / 'forward_10hz.mp4').stat().st_size > 1_000_000
        and (p / 'frames_10hz.parquet').is_file()
    ])
    print(f'[FULL545_DATA] Found {len(done_dirs)} complete v2.6 continuous flights (linked {n_linked} existing .pt latents)...', flush=True)

    windows: List[Dict[str, Any]] = []
    obs_targets: Dict[str, Dict[str, Any]] = {}
    flight_stats: List[Dict[str, Any]] = []

    for fdir in done_dirs:
        rid = fdir.name
        meta = by_rid.get(rid)
        if meta is None:
            continue
        work_date = str(meta['work_date'])
        split = 'val' if work_date >= '2026-12-01' else 'train'

        df = pd.read_parquet(fdir / 'frames_10hz.parquet')
        n = len(df)
        min_i = (HIST_FRAMES - 1) * STRIDE_10HZ
        max_i = n - FUT_FRAMES * STRIDE_10HZ - 1
        if max_i <= min_i:
            continue

        g_clip = _safe(df['anom_ground_clip'].to_numpy(), 0.0) > 0.5
        d_gap = _safe(df['anom_data_gap'].to_numpy(), 0.0) > 0.5
        bad = g_clip | d_gap

        c_clip = _safe(df['anom_canopy_clip'].to_numpy(), 0.0) > 0.5
        s_clip = _safe(df['anom_sling_clip'].to_numpy(), 0.0) > 0.5
        top_v26 = _safe(df['terr_z_top_v26_m'].to_numpy(), 100.0)
        cop30 = _safe(df['terr_z_cop30_m'].to_numpy(), 100.0)
        chm1m = _safe(df['terr_chm_1m_m'].to_numpy(), 0.0) if 'terr_chm_1m_m' in df.columns else np.maximum(0.0, top_v26 - cop30)
        obs_arr = top_v26 - cop30
        clr_true = _safe(df['render_z_m'].to_numpy(), 120.0) - top_v26
        swing_arr = _safe(df['rec_swing_deg'].to_numpy(), 0.0)
        tension_arr = _safe(df['rec_tension_N'].to_numpy(), 0.0)
        soc_arr = _safe(df['meas_soc_pct'].to_numpy(), 70.0)
        vxy_arr = _safe(df['meas_vxy_mps'].to_numpy(), 0.0)
        load_arr = _safe(df['meas_load_kg'].to_numpy(), 0.0)
        is_ld_arr = _safe(df['rec_is_loaded'].to_numpy(), 0.0)

        kept = 0
        rejected_anom = 0
        for t0 in range(min_i, max_i, SAMPLE_STEP_10HZ):
            span_lo = t0 - (HIST_FRAMES - 1) * STRIDE_10HZ
            span_hi = t0 + FUT_FRAMES * STRIDE_10HZ
            if np.any(bad[span_lo : span_hi + 1]):
                rejected_anom += 1
                continue
            if float(np.mean(vxy_arr[t0 : span_hi + 1])) < 1.2 and float(np.max(load_arr[t0 : span_hi + 1])) < 20.0:
                continue

            hist_idxs = np.arange(span_lo, t0 + 1, STRIDE_10HZ, dtype=np.int64)
            fut_idxs = np.arange(t0 + STRIDE_10HZ, span_hi + 1, STRIDE_10HZ, dtype=np.int64)
            st20 = extract_onboard_state_20d_from_row(df, t0, hist_idxs)
            act16 = extract_action_tokens_16x7(df, t0, fut_idxs)

            fut_clr = clr_true[t0 + 1 : span_hi + 1]
            fut_min_clr = float(np.min(fut_clr))
            fut_mean_clr = float(np.mean(fut_clr))
            fut_max_swing = float(np.max(swing_arr[t0 + 1 : span_hi + 1]))
            fut_mean_ten = float(np.mean(tension_arr[t0 + 1 : span_hi + 1]))
            fut_soc_drop = float(max(0.0, soc_arr[t0] - soc_arr[span_hi]))
            fut_load_kg = float(np.mean(load_arr[t0 + 1 : span_hi + 1]))
            fut_loaded_frac = float(np.mean(is_ld_arr[t0 + 1 : span_hi + 1]))
            fut_dist_m = float(np.sum(vxy_arr[t0 + 1 : span_hi + 1]) * 0.1)
            fut_can_clip = bool(np.any(c_clip[t0 + 1 : span_hi + 1]))
            fut_slg_clip = bool(np.any(s_clip[t0 + 1 : span_hi + 1]))

            unsafe_flag = 1.0 if (fut_min_clr < 19.3 or fut_can_clip or fut_slg_clip or fut_max_swing > 30.0) else 0.0
            clr_score = float(np.clip((fut_min_clr - 15.0) / 18.0, 0.0, 1.0))
            prod_score = float(np.clip((fut_load_kg / 85.0) * (fut_dist_m / 90.0), 0.0, 1.0))
            utility = 0.65 * clr_score + 0.35 * prod_score - 0.55 * unsafe_flag

            clr_16 = np.clip((clr_true[fut_idxs] - 15.0) / 10.0, -2.0, 2.5)
            obs_16 = np.clip(obs_arr[fut_idxs] / 10.0, -3.0, 4.0)
            fut_max_obs = float(np.max(obs_arr[t0 + 1 : span_hi + 1]))
            fut_max_chm = float(np.max(chm1m[t0 + 1 : span_hi + 1]))
            obs_haz = 1.0 if (fut_max_obs >= 5.0 or fut_max_chm >= 10.0) else 0.0
            obs_safe_u = float(np.clip(1.0 - max(0.0, fut_max_obs) / 20.0, -0.5, 1.0))

            wid = f'{rid}_f{t0:05d}'
            obs_targets[wid] = {
                'obs_16': [round(float(x), 4) for x in obs_16],
                'fut_max_obs_m': round(fut_max_obs, 3),
                'fut_max_chm_m': round(fut_max_chm, 3),
                'obs_hazard': float(obs_haz),
                'obs_safe_u': round(obs_safe_u, 5),
            }
            windows.append({
                'wid': wid, 'rid': rid, 'work_date': work_date, 'split': split,
                't0_idx': int(t0), 'hist_idxs': hist_idxs.tolist(), 'fut_idxs': fut_idxs.tolist(),
                'state20': st20.tolist(), 'action_tok': act16.tolist(), 'clr_16': clr_16.tolist(),
                'fut_min_clr_m': round(fut_min_clr, 3), 'fut_mean_clr_m': round(fut_mean_clr, 3),
                'fut_max_swing_deg': round(fut_max_swing, 3), 'fut_mean_tension_N': round(fut_mean_ten, 2),
                'fut_soc_drop_pct': round(fut_soc_drop, 3), 'fut_load_kg': round(fut_load_kg, 2),
                'fut_loaded_frac': round(fut_loaded_frac, 3), 'fut_dist_m': round(fut_dist_m, 2),
                'fut_unsafe': float(unsafe_flag), 'fut_utility': round(utility, 5),
                'fut_canopy_clip': int(fut_can_clip), 'fut_sling_clip': int(fut_slg_clip),
            })
            kept += 1

        flight_stats.append({
            'rid': rid, 'work_date': work_date, 'split': split,
            'n_frames': n, 'kept_windows': kept, 'rejected_anom': rejected_anom,
        })

    tr_rids = {w['rid'] for w in windows if w['split'] == 'train'}
    va_rids = {w['rid'] for w in windows if w['split'] == 'val'}
    tr_dates = {w['work_date'] for w in windows if w['split'] == 'train'}
    va_dates = {w['work_date'] for w in windows if w['split'] == 'val'}
    assert tr_rids.isdisjoint(va_rids), 'LEAKAGE: overlapping flights!'
    assert tr_dates.isdisjoint(va_dates), 'LEAKAGE: overlapping dates!'

    n_already_enc = sum(1 for r in (tr_rids | va_rids) if (LAT_DIR / f'{r}.pt').exists())
    manifest = {
        'n_flights_locked': len(flight_stats),
        'n_train_flights': len(tr_rids),
        'n_val_flights': len(va_rids),
        'train_dates': sorted(tr_dates),
        'val_dates': sorted(va_dates),
        'zero_flight_overlap': True,
        'zero_date_overlap': True,
        'n_train_windows': sum(1 for w in windows if w['split'] == 'train'),
        'n_val_windows': sum(1 for w in windows if w['split'] == 'val'),
        'n_already_encoded_flights': n_already_enc,
        'n_remaining_to_encode': len(tr_rids | va_rids) - n_already_enc,
        'flights': flight_stats,
    }
    man_p = OUT_DIR / 'full_v26_manifest.json'
    win_p = OUT_DIR / 'full_v26_windows.jsonl'
    obs_p = OUT_DIR / 'full_v26_obs_targets.json'
    man_p.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    win_p.write_text('\n'.join(json.dumps(w) for w in windows) + '\n', encoding='utf-8')
    obs_p.write_text(json.dumps(obs_targets) + '\n', encoding='utf-8')

    # Spec-named alias symlinks + SHA-256 provenance digest
    alias_win = OUT_DIR / 'full_545_windows.jsonl'
    if not alias_win.exists():
        os.symlink('full_v26_windows.jsonl', str(alias_win))
    prov = {
        'n_flights_locked': manifest['n_flights_locked'],
        'n_train_flights': manifest['n_train_flights'],
        'n_val_flights': manifest['n_val_flights'],
        'n_train_windows': manifest['n_train_windows'],
        'n_val_windows': manifest['n_val_windows'],
        'zero_flight_overlap': True,
        'zero_date_overlap': True,
        'train_dates': manifest['train_dates'],
        'val_dates': manifest['val_dates'],
        'full_v26_manifest_sha256': sha256_file(man_p),
        'full_545_windows_sha256': sha256_file(win_p),
        'full_v26_obs_targets_sha256': sha256_file(obs_p),
    }
    (OUT_DIR / 'full_545_provenance.json').write_text(json.dumps(prov, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in manifest.items() if k != 'flights'}, indent=2), flush=True)

if __name__ == '__main__':
    main()
