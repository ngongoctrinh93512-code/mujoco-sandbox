#!/usr/bin/env python3
"""Stage 1 Clean Dataset Builder (`v2.6_pilot_50`) from latest A0048_S0035 1080p@10Hz continuous flights.

Hard scientific rules (SPEC_WAM_V26_GPU016_20261227.md):
  1) Strict temporal split by work_date (ZERO same-flight, ZERO same-day leakage!).
     - Train: work_date <= 2026-11-27
     - Val:   work_date >= 2026-12-01
  2) Strict anomaly filtering: reject any window containing anom_ground_clip==1 or anom_data_gap==1.
  3) Pure-onboard + Coarse-30m-DEM inputs ONLY (ZERO terr_chm_1m, ZERO future lookahead in inputs!).
  4) 2.0 Hz causal temporal layout matching Wan2.2 VAE stride-4:
     - History: 17 frames (dt=0.5s, 8.0s causal forward-camera video -> 5 WanVAE latent steps)
     - Future:  16 frames (dt=0.5s, 8.0s future video -> 4 WanVAE latent steps, exact OpenWAM horizon!)
  5) Rich ground-truth future safety/return supervision & matched counterfactual validation pairs.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

FLIGHTS_DIR = Path("/data/openwam_A0048_v26_1080p10hz/flights")
INDEX_PARQUET = Path("/data/openwam_A0048_v26_1080p10hz/flights_index_v26.parquet")
OUT_DIR = Path("/data/wam_v26_gpu016/data/pilot_50")

STRIDE_10HZ = 5       # 10 Hz / 5 = 2.0 Hz (0.5 s per step)
HIST_FRAMES = 17      # 17 frames = 8.0 s causal history (Wan2.2 1+4*4)
FUT_FRAMES = 16       # 16 frames = 8.0 s future horizon (Wan2.2 4*4 -> 4 latent frames)
SAMPLE_STEP_10HZ = 40 # sample candidate window every 4.0 s along each flight


def _safe(arr: np.ndarray, default: float = 0.0) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    return np.where(np.isfinite(a), a, default)


def extract_onboard_state_20d_from_row(df: pd.DataFrame, idx: int, hist_idxs: np.ndarray) -> np.ndarray:
    """Strictly pure-onboard + Coarse-30m-DEM 20D proprioception state (ZERO CHM, ZERO future!)."""
    r = df.iloc[idx]
    h_df = df.iloc[hist_idxs]

    soc = float(r.get("meas_soc_pct", 70.0)) / 100.0
    load_kg = float(r.get("meas_load_kg", 0.0)) / 100.0
    is_loaded = float(r.get("rec_is_loaded", 0.0))
    vx = float(r.get("rec_vx_mps", 0.0)) / 15.0
    vy = float(r.get("rec_vy_mps", 0.0)) / 15.0
    vz = float(r.get("rec_vz_mps", 0.0)) / 10.0
    vxy = float(r.get("meas_vxy_mps", 0.0)) / 15.0
    rel_h = float(r.get("meas_rel_h_m", 20.0)) / 60.0
    # Pure onboard downward radar (cleaned 5Hz jump-filtered)
    radar_m = float(r.get("meas_radar_alt_clean_m", 20.0))
    if not math.isfinite(radar_m):
        radar_m = 20.0
    radar_norm = float(np.clip(radar_m, 0.0, 60.0)) / 30.0
    radar_locked = 1.0 if float(r.get("meas_radar_source_flag", 1.0)) >= 0 else 0.0

    # Coarse 30m bare-earth DEM ONLY (terr_z_cop30_m) — STRICTLY ZERO terr_chm_1m!
    raw_z = float(r.get("raw_z_m", 120.0))
    cop30 = float(r.get("terr_z_cop30_m", raw_z - 20.0))
    agl_cop30 = float(np.clip(raw_z - cop30, -10.0, 120.0)) / 40.0

    # Onboard IMU attitude & sling dynamics (causal past only!)
    roll = float(r.get("rec_est_roll_deg", 0.0)) / 30.0
    pitch = float(r.get("rec_est_pitch_deg", 0.0)) / 30.0
    yaw_rad = math.radians(float(r.get("rec_yaw_deg", 0.0)))
    yaw_sin, yaw_cos = math.sin(yaw_rad), math.cos(yaw_rad)
    swing = float(r.get("rec_swing_deg", 0.0)) / 25.0
    tension = float(r.get("rec_tension_N", 0.0)) / 1200.0

    # Causal 2s history statistics (radar trend + tension std + phase progress)
    rad_h = _safe(h_df["meas_radar_alt_clean_m"].to_numpy(), 20.0)
    rad_slope = float(np.clip(rad_h[-1] - rad_h[0], -30.0, 30.0)) / 30.0
    ten_h = _safe(h_df["rec_tension_N"].to_numpy(), 0.0)
    ten_std = float(np.clip(np.std(ten_h[-5:]), 0.0, 300.0)) / 150.0
    phase_id = float(r.get("rec_phase_id", 0.0)) / 6.0

    st20 = np.array([
        soc, load_kg, is_loaded, vx, vy, vz, vxy, rel_h,
        radar_norm, radar_locked, agl_cop30, roll, pitch,
        yaw_sin, yaw_cos, swing, tension, rad_slope, ten_std, phase_id,
    ], dtype=np.float32)
    return np.nan_to_num(st20, nan=0.0, posinf=2.0, neginf=-2.0)


def extract_action_tokens_16x7(df: pd.DataFrame, idx: int, fut_idxs: np.ndarray) -> np.ndarray:
    """Prospective 16x7 action command tokens (relative to current pose & Coarse-30m-DEM ONLY!)."""
    r0 = df.iloc[idx]
    f_df = df.iloc[fut_idxs]
    x0 = float(r0.get("raw_x_m", 0.0))
    y0 = float(r0.get("raw_y_m", 0.0))
    yaw0 = math.radians(float(r0.get("rec_yaw_deg", 0.0)))
    cy, sy = math.cos(yaw0), math.sin(yaw0)

    dx = _safe(f_df["raw_x_m"].to_numpy(), x0) - x0
    dy = _safe(f_df["raw_y_m"].to_numpy(), y0) - y0
    # Body-frame forward & lateral planned offsets
    fwd = dx * cy + dy * sy
    lat = -dx * sy + dy * cy

    kg = _safe(f_df["meas_load_kg"].to_numpy(), 0.0) / 72.0
    vxy = np.clip(_safe(f_df["meas_vxy_mps"].to_numpy(), 0.0), 0.0, 15.0) / 12.0
    vup = np.clip(_safe(f_df["meas_vup_mps"].to_numpy(), 0.0), -8.0, 8.0) / 6.0
    # Planned height above Coarse-30m-DEM (NEVER CHM!)
    h_cop30 = np.clip(_safe(f_df["raw_z_m"].to_numpy()) - _safe(f_df["terr_z_cop30_m"].to_numpy()), -10.0, 120.0) / 30.0
    loaded = _safe(f_df["rec_is_loaded"].to_numpy(), 0.0)
    u = np.linspace(1.0 / 16.0, 1.0, 16, dtype=np.float32)

    tok = np.stack([
        kg,
        np.clip(lat / 30.0, -2.0, 2.0),
        vxy,
        vup,
        h_cop30,
        loaded,
        np.clip(fwd / 80.0, -1.5, 1.5) * 0.5 + 0.5 * u,
    ], axis=1).astype(np.float32)
    return np.nan_to_num(tok, nan=0.0, posinf=2.0, neginf=-2.0)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    idx_df = pd.read_parquet(INDEX_PARQUET)
    by_rid = {str(r["rid"]): r for _, r in idx_df.iterrows()}

    done_dirs = sorted([p for p in FLIGHTS_DIR.iterdir() if (p / "done.json").is_file() and (p / "forward_10hz.mp4").is_file()])
    # Lock up to first 55 complete flights for Stage 1 fast pilot (40+ train / 12+ val)
    locked = done_dirs[:55]
    print(f"[PILOT50] Locking {len(locked)} complete v2.6 continuous flights...", flush=True)

    windows: List[Dict[str, Any]] = []
    flight_stats: List[Dict[str, Any]] = []

    for fdir in locked:
        rid = fdir.name
        meta = by_rid.get(rid)
        if meta is None:
            continue
        work_date = str(meta["work_date"])
        split = "val" if work_date >= "2026-12-01" else "train"

        df = pd.read_parquet(fdir / "frames_10hz.parquet")
        n = len(df)
        min_i = (HIST_FRAMES - 1) * STRIDE_10HZ
        max_i = n - FUT_FRAMES * STRIDE_10HZ - 1
        if max_i <= min_i:
            continue

        g_clip = _safe(df["anom_ground_clip"].to_numpy(), 0.0) > 0.5
        d_gap = _safe(df["anom_data_gap"].to_numpy(), 0.0) > 0.5
        bad = g_clip | d_gap

        c_clip = _safe(df["anom_canopy_clip"].to_numpy(), 0.0) > 0.5
        s_clip = _safe(df["anom_sling_clip"].to_numpy(), 0.0) > 0.5
        # True canopy clearance over Meta 1m CHM (SUPERVISION TARGET ONLY, NEVER IN INPUTS!)
        clr_true = _safe(df["render_z_m"].to_numpy(), 120.0) - _safe(df["terr_z_top_v26_m"].to_numpy(), 100.0)
        swing_arr = _safe(df["rec_swing_deg"].to_numpy(), 0.0)
        tension_arr = _safe(df["rec_tension_N"].to_numpy(), 0.0)
        soc_arr = _safe(df["meas_soc_pct"].to_numpy(), 70.0)
        vxy_arr = _safe(df["meas_vxy_mps"].to_numpy(), 0.0)
        load_arr = _safe(df["meas_load_kg"].to_numpy(), 0.0)
        is_ld_arr = _safe(df["rec_is_loaded"].to_numpy(), 0.0)

        kept = 0
        rejected_anom = 0
        for t0 in range(min_i, max_i, SAMPLE_STEP_10HZ):
            span_lo = t0 - (HIST_FRAMES - 1) * STRIDE_10HZ
            span_hi = t0 + FUT_FRAMES * STRIDE_10HZ
            # Strict anomaly filtering across entire causal+future span
            if np.any(bad[span_lo : span_hi + 1]):
                rejected_anom += 1
                continue
            # Keep active flight segments (skip prolonged idle ground hovering)
            if float(np.mean(vxy_arr[t0 : span_hi + 1])) < 1.2 and float(np.max(load_arr[t0 : span_hi + 1])) < 20.0:
                continue

            hist_idxs = np.arange(span_lo, t0 + 1, STRIDE_10HZ, dtype=np.int64)
            fut_idxs = np.arange(t0 + STRIDE_10HZ, span_hi + 1, STRIDE_10HZ, dtype=np.int64)
            assert len(hist_idxs) == HIST_FRAMES and len(fut_idxs) == FUT_FRAMES

            st20 = extract_onboard_state_20d_from_row(df, t0, hist_idxs)
            act16 = extract_action_tokens_16x7(df, t0, fut_idxs)

            # Realized future physical & safety outcomes (SUPERVISION ONLY)
            fut_clr = clr_true[t0 + 1 : span_hi + 1]
            fut_min_clr = float(np.min(fut_clr))
            fut_mean_clr = float(np.mean(fut_clr))
            fut_max_swing = float(np.max(swing_arr[t0 + 1 : span_hi + 1]))
            fut_mean_ten = float(np.mean(tension_arr[t0 + 1 : span_hi + 1]))
            fut_soc_drop = max(0.0, float(soc_arr[t0] - soc_arr[span_hi]))
            fut_can_clip = bool(np.any(c_clip[t0 + 1 : span_hi + 1]))
            fut_slg_clip = bool(np.any(s_clip[t0 + 1 : span_hi + 1]))
            fut_dist_m = float(np.mean(vxy_arr[t0 + 1 : span_hi + 1])) * (FUT_FRAMES * 0.5)
            fut_load_kg = float(np.mean(load_arr[t0 + 1 : span_hi + 1]))
            fut_loaded_frac = float(np.mean(is_ld_arr[t0 + 1 : span_hi + 1]))

            # Safety-gated physical utility target in [0, 1]:
            # Combines canopy clearance safety margin + productive speed/payload progress - swing/energy risk
            safe_clr_score = float(np.clip((fut_min_clr - 1.5) / 14.0, 0.0, 1.0))
            swing_ok_score = float(np.clip(1.0 - max(0.0, fut_max_swing - 8.0) / 18.0, 0.0, 1.0))
            prod_score = float(np.clip((fut_dist_m / 85.0) * (0.45 + 0.55 * min(fut_load_kg / 85.0, 1.15)), 0.0, 1.0))
            energy_pen = float(np.clip(fut_soc_drop / 6.0, 0.0, 0.35))
            unsafe_flag = 1.0 if (fut_can_clip or fut_slg_clip or fut_min_clr < 3.5 or fut_max_swing > 20.0) else 0.0
            if unsafe_flag > 0.5:
                utility = float(np.clip(0.18 * safe_clr_score + 0.10 * prod_score, 0.01, 0.25))
            else:
                utility = float(np.clip(0.45 * safe_clr_score + 0.20 * swing_ok_score + 0.45 * prod_score - 0.15 * energy_pen, 0.20, 0.98))

            # 16-step future clearance profile (norm) for dense auxiliary future supervision
            clr_16 = np.clip(clr_true[fut_idxs] / 25.0, -0.5, 2.5).astype(np.float32)

            windows.append({
                "wid": f"{rid}_f{t0:05d}",
                "rid": rid,
                "work_date": work_date,
                "split": split,
                "t0_idx": int(t0),
                "hist_idxs": hist_idxs.tolist(),
                "fut_idxs": fut_idxs.tolist(),
                "state20": st20.tolist(),
                "action_tok": act16.tolist(),
                "clr_16": clr_16.tolist(),
                "fut_min_clr_m": round(fut_min_clr, 3),
                "fut_mean_clr_m": round(fut_mean_clr, 3),
                "fut_max_swing_deg": round(fut_max_swing, 3),
                "fut_mean_tension_N": round(fut_mean_ten, 2),
                "fut_soc_drop_pct": round(fut_soc_drop, 3),
                "fut_load_kg": round(fut_load_kg, 2),
                "fut_loaded_frac": round(fut_loaded_frac, 3),
                "fut_dist_m": round(fut_dist_m, 2),
                "fut_unsafe": float(unsafe_flag),
                "fut_utility": round(utility, 5),
                "fut_canopy_clip": int(fut_can_clip),
                "fut_sling_clip": int(fut_slg_clip),
            })
            kept += 1

        flight_stats.append({
            "rid": rid, "work_date": work_date, "split": split,
            "n_frames": n, "kept_windows": kept, "rejected_anom": rejected_anom,
        })

    # Verify ZERO flight/date leakage between train and val
    tr_rids = {w["rid"] for w in windows if w["split"] == "train"}
    va_rids = {w["rid"] for w in windows if w["split"] == "val"}
    tr_dates = {w["work_date"] for w in windows if w["split"] == "train"}
    va_dates = {w["work_date"] for w in windows if w["split"] == "val"}
    assert tr_rids.isdisjoint(va_rids), "LEAKAGE: overlapping flights!"
    assert tr_dates.isdisjoint(va_dates), "LEAKAGE: overlapping dates!"

    n_tr = sum(1 for w in windows if w["split"] == "train")
    n_va = sum(1 for w in windows if w["split"] == "val")
    unsafe_tr = sum(1 for w in windows if w["split"] == "train" and w["fut_unsafe"] > 0.5)
    unsafe_va = sum(1 for w in windows if w["split"] == "val" and w["fut_unsafe"] > 0.5)

    # Save compact manifest & tensors
    manifest = {
        "n_flights_locked": len(flight_stats),
        "n_train_flights": len(tr_rids),
        "n_val_flights": len(va_rids),
        "train_dates": sorted(tr_dates),
        "val_dates": sorted(va_dates),
        "zero_flight_overlap": True,
        "zero_date_overlap": True,
        "stride_10hz": STRIDE_10HZ,
        "hist_frames": HIST_FRAMES,
        "fut_frames": FUT_FRAMES,
        "n_train_windows": n_tr,
        "n_val_windows": n_va,
        "unsafe_train_windows": unsafe_tr,
        "unsafe_val_windows": unsafe_va,
        "flights": flight_stats,
    }
    (OUT_DIR / "pilot50_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (OUT_DIR / "pilot50_windows.jsonl").write_text(
        "\n".join(json.dumps(w) for w in windows) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != "flights"}, indent=2))


if __name__ == "__main__":
    main()
