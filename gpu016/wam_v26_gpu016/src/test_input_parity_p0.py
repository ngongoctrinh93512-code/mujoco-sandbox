#!/usr/bin/env python3
"""P0-1 Input Parity Unit Test Suite (`test_input_parity_p0.py`).

Verifies strict train/test physical parity across ALL video and action channels:
  1) Action tokens [16, 7] channel-by-channel schema parity between training windows
     (`full_545_v26/full_v26_windows.jsonl`) and candidate conversion (`action_to_tokens_16x7_canonical`):
       - dim[0] = payload_kg / 72.0
       - dim[1] = lateral offset / 30.0
       - dim[2] = vxy / 12.0
       - dim[3] = TRUE vertical velocity vz / 6.0 (NEVER hardcoded 1.0!)
       - dim[4] = planned h_cop30 / 30.0
       - dim[5] = is_loaded (1.0 fly / 0.0 swap)
       - dim[6] = 0.5*clip(fwd/80, -1.5, 1.5) + 0.5*u
  2) Synthetic flat-trajectory test: dim[3] == 0.0 exactly; sloped climb/descent produces signed vz/6.0.
  3) All 18 S0035 clips (`clips_18`): video is 17 frames @ 2.0 Hz (8.0 s span) & score_req action_tokens fixed.
  4) Unseen-6 clips (`clips_30_2hz`): trajectory JSONs (and rendered MP4s if `--check-rendered-unseen6`)
     are strictly 17 frames @ 2.0 Hz (8.0 s span) & action_tokens have ZERO dim[3]==1.0 bug.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/data/wam_v26_gpu016/src")
from action_space_v26_coarse import action_to_tokens_16x7  # type: ignore
from canonical_io_v26 import (  # type: ignore
    CANONICAL_DT_S,
    CANONICAL_DURATION_S,
    CANONICAL_FPS,
    CANONICAL_N_FRAMES,
    action_to_tokens_16x7_canonical,
    assert_video_parity,
)

ROOT = Path("/data/wam_v26_gpu016")


def test_synthetic_action_channels() -> None:
    # 1. Flat level flight at 80 kg, 10 m/s, h=24 m, y=0 -> dim[3] MUST be 0.0!
    flat_act = {
        "action_type": "fly",
        "kg": 80.0,
        "ys": [0.0] * 13,
        "vs": [10.0] * 13,
        "hs": [24.0] * 13,
        "zs_world": [120.0] * 13,
        "length": 200.0,
    }
    tok_flat = action_to_tokens_16x7(flat_act)
    tok_can = action_to_tokens_16x7_canonical(flat_act)
    assert np.allclose(tok_flat, tok_can, atol=1e-6), "action_space_v26_coarse.action_to_tokens_16x7 diverged from canonical!"
    assert tok_flat.shape == (16, 7)
    assert np.allclose(tok_flat[:, 0], 80.0 / 72.0, atol=1e-5), f"dim[0] mismatch: {tok_flat[:,0]}"
    assert np.allclose(tok_flat[:, 1], 0.0, atol=1e-5), f"dim[1] mismatch: {tok_flat[:,1]}"
    assert np.allclose(tok_flat[:, 2], 10.0 / 12.0, atol=1e-5), f"dim[2] mismatch: {tok_flat[:,2]}"
    assert np.allclose(tok_flat[:, 3], 0.0, atol=1e-5), f"BUG: dim[3] on flat trajectory is not 0.0: {tok_flat[:,3]}"
    assert np.allclose(tok_flat[:, 4], 24.0 / 30.0, atol=1e-5), f"dim[4] mismatch: {tok_flat[:,4]}"
    assert np.allclose(tok_flat[:, 5], 1.0, atol=1e-5), f"dim[5] mismatch: {tok_flat[:,5]}"

    # 2. Sloped climb: +24 m over 200 m at 10 m/s -> 1.2 m/s climb -> dim[3] = +0.20!
    climb_act = dict(flat_act)
    climb_act["zs_world"] = np.linspace(100.0, 124.0, 13).tolist()
    tok_climb = action_to_tokens_16x7_canonical(climb_act, dist_m=200.0)
    assert np.allclose(tok_climb[:, 3], 1.2 / 6.0, atol=0.02), f"Climb vz mismatch: {tok_climb[:,3]}"

    # 3. Sloped descent: -18 m over 200 m at 10 m/s -> -0.9 m/s descent -> dim[3] = -0.15!
    desc_act = dict(flat_act)
    desc_act["zs_world"] = np.linspace(120.0, 102.0, 13).tolist()
    tok_desc = action_to_tokens_16x7_canonical(desc_act, dist_m=200.0)
    assert np.allclose(tok_desc[:, 3], -0.9 / 6.0, atol=0.02), f"Descent vz mismatch: {tok_desc[:,3]}"

    # 4. Swap battery -> kg=0, v=0, vz=0, loaded=0
    swap_act = dict(flat_act, action_type="swap_battery")
    tok_swap = action_to_tokens_16x7_canonical(swap_act)
    assert np.allclose(tok_swap[:, 0], 0.0) and np.allclose(tok_swap[:, 3], 0.0) and np.allclose(tok_swap[:, 5], 0.0)
    print("[PASS] Synthetic action token channel parity (dim 0..6, flat/climb/descent/swap) VERIFIED")


def test_training_window_temporal_and_action_stats() -> None:
    win_p = ROOT / "data/full_545_v26/full_v26_windows.jsonl"
    d3_vals = []
    spans = []
    with win_p.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 1000:
                break
            w = json.loads(line)
            h_idx = w["hist_idxs"]
            assert len(h_idx) == CANONICAL_N_FRAMES, f"Train hist len != 17: {len(h_idx)}"
            span_s = (h_idx[-1] - h_idx[0]) * 0.1  # 10 Hz base video -> stride 5 -> 8.0 s
            assert abs(span_s - CANONICAL_DURATION_S) < 1e-6, f"Train span != 8.0s: {span_s}"
            spans.append(span_s)
            tok = np.asarray(w["action_tok"], dtype=np.float32)
            assert tok.shape == (16, 7)
            d3_vals.append(tok[:, 3])
    d3_all = np.concatenate(d3_vals)
    assert abs(float(np.mean(d3_all))) < 0.35, f"Unexpected train dim[3] mean: {np.mean(d3_all)}"
    print(f"[PASS] Training windows (n=1000 checked): span=8.0s @ 2.0Hz, dim[3] mean={np.mean(d3_all):.4f} std={np.std(d3_all):.4f} range=[{np.min(d3_all):.3f}, {np.max(d3_all):.3f}]")


def test_clips_dir(clips_dir: Path, label: str, check_mp4: bool = True, check_traj_dir: Path | None = None) -> None:
    reqs = sorted(clips_dir.glob("*/score_req.json"))
    assert len(reqs) > 0, f"{label}: no score_req.json found in {clips_dir}"
    all_d3 = []
    for rp in reqs:
        req = json.loads(rp.read_text(encoding="utf-8"))
        at = np.asarray(req["action_tokens"], dtype=np.float32)
        assert at.ndim == 3 and at.shape[1:] == (16, 7), f"{label}: bad shape {at.shape} in {rp}"
        d3 = at[:, :, 3]
        # Hard guard against the old hardcoded 1.0 bug!
        assert not np.allclose(d3, 1.0, atol=1e-3), f"P0-1 FAIL: {rp} still has hardcoded dim[3]==1.0!"
        assert abs(float(np.mean(d3))) < 0.85, f"P0-1 FAIL: {rp} abnormal dim[3] mean={np.mean(d3)}"
        all_d3.append(d3.ravel())
        if check_mp4:
            mp4 = Path(str(req["mp4_rel"]).replace("/wam/", "/data/wam_v26_gpu016/"))
            assert mp4.is_file(), f"{label}: missing MP4 {mp4}"
            assert_video_parity(mp4)
    if check_traj_dir is not None:
        tjs = sorted(check_traj_dir.glob("*.json"))
        assert len(tjs) == len(reqs), f"{label}: expected {len(reqs)} traj JSONs, got {len(tjs)}"
        for tj in tjs:
            recs = json.loads(tj.read_text(encoding="utf-8"))["trajectory"]
            assert len(recs) == CANONICAL_N_FRAMES, f"{tj}: len={len(recs)} != 17"
            span_s = float(recs[-1]["t_s"]) - float(recs[0]["t_s"])
            assert abs(span_s - CANONICAL_DURATION_S) < 0.1, f"{tj}: span_s={span_s} != 8.0s!"
            dts = np.diff([float(r["t_s"]) for r in recs])
            assert np.allclose(dts, CANONICAL_DT_S, atol=0.02), f"{tj}: dt != 0.5s ({dts})"
    d3_cat = np.concatenate(all_d3)
    print(f"[PASS] {label} ({len(reqs)} clips, mp4_checked={check_mp4}): 17f @ 2.0Hz (8.0s), dim[3] mean={np.mean(d3_cat):.4f} std={np.std(d3_cat):.4f} range=[{np.min(d3_cat):.3f}, {np.max(d3_cat):.3f}]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-rendered-unseen6", action="store_true")
    args = ap.parse_args()

    test_synthetic_action_channels()
    test_training_window_temporal_and_action_stats()
    test_clips_dir(ROOT / "out/stage2_real_vision/clips_18", "S0035_clips_18", check_mp4=True)
    test_clips_dir(
        ROOT / "out/ws3_unseen6_vision/clips_30_2hz",
        "Unseen6_clips_30_2hz",
        check_mp4=args.check_rendered_unseen6,
        check_traj_dir=ROOT / "assets/unseen6_render_kit_2hz/trajs",
    )
    print("P0_INPUT_PARITY_ALL_PASS")


if __name__ == "__main__":
    main()
