#!/usr/bin/env python3
"""Stage 2 Incremental Full-Scale v2.6 Dataset Builder (ALL landed 1080p@10Hz continuous flights).

- Strictly preserves temporal work_date holdout: Train <= 2026-11-28, Val >= 2026-12-01 (ZERO flight/date overlap!).
- Strictly rejects any window with anom_ground_clip==1 or anom_data_gap==1.
- Builds BOTH full_v26_windows.jsonl AND full_v26_obs_targets.json (H_obs = terr_z_top_v26 - terr_z_cop30).
- Symlinks already-encoded 5-step causal latents from data/pilot_50/latents_5t/*.pt into data/full_v26/latents_5t/
  so ZERO prior GPU encoding work is duplicated!
"""
from __future__ import annotations
import json, math, os
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, "/data/wam_v26_gpu016/src")
from build_pilot50_dataset import (
    FLIGHTS_DIR, INDEX_PARQUET, STRIDE_10HZ, HIST_FRAMES, FUT_FRAMES, SAMPLE_STEP_10HZ,
    _safe, extract_onboard_state_20d_from_row, extract_action_tokens_16x7,
)

OUT_DIR = Path("/data/wam_v26_gpu016/data/full_v26")
LAT_DIR = OUT_DIR / "latents_5t"
PILOT_LAT_DIR = Path("/data/wam_v26_gpu016/data/pilot_50/latents_5t")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LAT_DIR.mkdir(parents=True, exist_ok=True)

    # Symlink already-encoded 5-step causal latents from pilot_50 (zero duplication!)
    n_linked = 0
    if PILOT_LAT_DIR.is_dir():
        for pt in sorted(PILOT_LAT_DIR.glob("*.pt")):
            dst = LAT_DIR / pt.name
            if not dst.exists():
                os.symlink(str(pt), str(dst))
                n_linked += 1

    idx_df = pd.read_parquet(INDEX_PARQUET)
    by_rid = {str(r["rid"]): r for _, r in idx_df.iterrows()}

    done_dirs = sorted([
        p for p in FLIGHTS_DIR.iterdir()
        if (p / "done.json").is_file()
        and (p / "forward_10hz.mp4").is_file()
        and (p / "forward_10hz.mp4").stat().st_size > 1_000_000
        and (p / "frames_10hz.parquet").is_file()
    ])
    print(f"[STAGE2_DATA] Found {len(done_dirs)} complete v2.6 continuous flights (linked {n_linked} pilot50 latents)...", flush=True)

    windows: List[Dict[str, Any]] = []
    obs_targets: Dict[str, Dict[str, Any]] = {}
    flight_stats: List[Dict[str, Any]] = []

    for fdir in done_dirs:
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
        top_v26 = _safe(df["terr_z_top_v26_m"].to_numpy(), 100.0)
        cop30 = _safe(df["terr_z_cop30_m"].to_numpy(), 100.0)
        chm1m = _safe(df["terr_chm_1m_m"].to_numpy(), 0.0) if "terr_chm_1m_m" in df.columns else np.maximum(0.0, top_v26 - cop30)
        obs_arr = top_v26 - cop30  # Exact unseen obstacle protrusion over Coarse-30m-DEM (SUPERVISION ONLY!)
        clr_true = _safe(df["render_z_m"].to_numpy(), 120.0) - top_v26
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
            fut_soc_drop = max(0.0, float(soc_arr[t0] - soc_arr[span_hi]))
            fut_can_clip = bool(np.any(c_clip[t0 + 1 : span_hi + 1]))
            fut_slg_clip = bool(np.any(s_clip[t0 + 1 : span_hi + 1]))
            fut_dist_m = float(np.mean(vxy_arr[t0 + 1 : span_hi + 1])) * (FUT_FRAMES * 0.5)
            fut_load_kg = float(np.mean(load_arr[t0 + 1 : span_hi + 1]))
            fut_loaded_frac = float(np.mean(is_ld_arr[t0 + 1 : span_hi + 1]))

            safe_clr_score = float(np.clip((fut_min_clr - 1.5) / 14.0, 0.0, 1.0))
            swing_ok_score = float(np.clip(1.0 - max(0.0, fut_max_swing - 8.0) / 18.0, 0.0, 1.0))
            prod_score = float(np.clip((fut_dist_m / 85.0) * (0.45 + 0.55 * min(fut_load_kg / 85.0, 1.15)), 0.0, 1.0))
            energy_pen = float(np.clip(fut_soc_drop / 6.0, 0.0, 0.35))
            unsafe_flag = 1.0 if (fut_can_clip or fut_slg_clip or fut_min_clr < 3.5 or fut_max_swing > 20.0) else 0.0
            if unsafe_flag > 0.5:
                utility = float(np.clip(0.18 * safe_clr_score + 0.10 * prod_score, 0.01, 0.25))
            else:
                utility = float(np.clip(0.45 * safe_clr_score + 0.20 * swing_ok_score + 0.45 * prod_score - 0.15 * energy_pen, 0.20, 0.98))

            clr_16 = np.clip(clr_true[fut_idxs] / 25.0, -0.5, 2.5).astype(np.float32)
            wid = f"{rid}_f{t0:05d}"

            obs_16 = obs_arr[fut_idxs].astype(np.float32)
            max_obs = float(np.max(obs_arr[t0 + 1 : span_hi + 1]))
            max_chm = float(np.max(chm1m[t0 + 1 : span_hi + 1]))
            obs_targets[wid] = {
                "obs_16": [round(float(x), 3) for x in obs_16],
                "max_obs_m": round(max_obs, 3),
                "max_chm_m": round(max_chm, 3),
            }

            windows.append({
                "wid": wid, "rid": rid, "work_date": work_date, "split": split,
                "t0_idx": int(t0), "hist_idxs": hist_idxs.tolist(), "fut_idxs": fut_idxs.tolist(),
                "state20": st20.tolist(), "action_tok": act16.tolist(), "clr_16": clr_16.tolist(),
                "fut_min_clr_m": round(fut_min_clr, 3), "fut_mean_clr_m": round(fut_mean_clr, 3),
                "fut_max_swing_deg": round(fut_max_swing, 3), "fut_mean_tension_N": round(fut_mean_ten, 2),
                "fut_soc_drop_pct": round(fut_soc_drop, 3), "fut_load_kg": round(fut_load_kg, 2),
                "fut_loaded_frac": round(fut_loaded_frac, 3), "fut_dist_m": round(fut_dist_m, 2),
                "fut_unsafe": float(unsafe_flag), "fut_utility": round(utility, 5),
                "fut_canopy_clip": int(fut_can_clip), "fut_sling_clip": int(fut_slg_clip),
            })
            kept += 1

        flight_stats.append({
            "rid": rid, "work_date": work_date, "split": split,
            "n_frames": n, "kept_windows": kept, "rejected_anom": rejected_anom,
        })

    tr_rids = {w["rid"] for w in windows if w["split"] == "train"}
    va_rids = {w["rid"] for w in windows if w["split"] == "val"}
    tr_dates = {w["work_date"] for w in windows if w["split"] == "train"}
    va_dates = {w["work_date"] for w in windows if w["split"] == "val"}
    assert tr_rids.isdisjoint(va_rids), "LEAKAGE: overlapping flights!"
    assert tr_dates.isdisjoint(va_dates), "LEAKAGE: overlapping dates!"

    n_already_enc = sum(1 for r in (tr_rids | va_rids) if (LAT_DIR / f"{r}.pt").exists())
    manifest = {
        "n_flights_locked": len(flight_stats),
        "n_train_flights": len(tr_rids),
        "n_val_flights": len(va_rids),
        "train_dates": sorted(tr_dates),
        "val_dates": sorted(va_dates),
        "zero_flight_overlap": True,
        "zero_date_overlap": True,
        "n_train_windows": sum(1 for w in windows if w["split"] == "train"),
        "n_val_windows": sum(1 for w in windows if w["split"] == "val"),
        "n_already_encoded_flights": n_already_enc,
        "n_remaining_to_encode": len(tr_rids | va_rids) - n_already_enc,
        "flights": flight_stats,
    }
    (OUT_DIR / "full_v26_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (OUT_DIR / "full_v26_windows.jsonl").write_text("\n".join(json.dumps(w) for w in windows) + "\n", encoding="utf-8")
    (OUT_DIR / "full_v26_obs_targets.json").write_text(json.dumps(obs_targets) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "flights"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
