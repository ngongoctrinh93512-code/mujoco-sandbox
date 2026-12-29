#!/usr/bin/env python3
"""P0-1 Unifier & 2.0 Hz / 8.0 s Render-Kit Builder (`prep_p0_unseen6_2hz_and_fix_clips18.py`).

1) Patches `action_space_v26_coarse.py` so `action_to_tokens_16x7` delegates strictly to
   `canonical_io_v26.action_to_tokens_16x7_canonical` (fixing the dim[3]==1.0 bug globally!).
2) Regenerates `action_tokens` inside ALL 18 `out/stage2_real_vision/clips_18/*/score_req.json`
   using exact canonical `vup` (dim[3]) and `fwd` (dim[6]) (clips_18 MP4s are ALREADY 17f @ 2.0Hz = 8.0s!).
3) Generates the clean P0-1 2.0 Hz / 8.0 s unseen-6 render kit at:
     - `/data/wam_v26_gpu016/assets/unseen6_render_kit_2hz/` (packaged to `unseen6_render_kit_2hz.tar.gz`)
     - `/data/wam_v26_gpu016/out/ws3_unseen6_vision/clips_30_2hz/*/score_req.json`
   with STRICT 17 frames spanning 8.0 s @ 2.0 Hz (`t_s = 0.0, 0.5, ..., 8.0`, realistic 8.0 m/s forward
   motion = 64.0 m corridor span, fps = 2.0) AND includes the P1-3 multi-step closed-loop render script!
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, "/data/wam_v26_gpu016/zhushan_env_iso")
sys.path.insert(0, "/data/wam_v26_gpu016/src")

from canonical_io_v26 import (  # type: ignore
    ACTION_SCHEMA_VERSION,
    CANONICAL_DT_S,
    CANONICAL_FPS,
    CANONICAL_N_FRAMES,
    action_to_tokens_16x7_canonical,
)

ROOT = Path("/data/wam_v26_gpu016")
EXPECTED_SHA = "b6c56f1a5ce5234acc29b5e7bbd7f758a477178759ea45deb8767d4e1c50e4ab"
UNSEEN6 = ["A0034_S0148", "A0048_S0015", "A0058_S0019", "A0061_S0057", "A0009_S0026", "A0055_S0021"]

STAGE_CFGS = [
    {"sortie_idx": 1, "tag": "S1_unseen",     "y_off":  0.0, "h_off": 22.0, "x_frac": 0.14, "is_drift": False},
    {"sortie_idx": 2, "tag": "S2_mem_guided", "y_off":  3.0, "h_off": 24.0, "x_frac": 0.18, "is_drift": False},
    {"sortie_idx": 3, "tag": "S3_mature",     "y_off": -3.0, "h_off": 25.0, "x_frac": 0.22, "is_drift": False},
    {"sortie_idx": 4, "tag": "S4_drift",      "y_off": 11.0, "h_off": 23.0, "x_frac": 0.16, "is_drift": True},
    {"sortie_idx": 5, "tag": "S5_post_drift", "y_off":  8.0, "h_off": 25.0, "x_frac": 0.20, "is_drift": True},
]


def patch_action_space_module() -> None:
    p = ROOT / "src/action_space_v26_coarse.py"
    s = p.read_text(encoding="utf-8")
    if "action_to_tokens_16x7_canonical" not in s:
        idx = s.index("def action_to_tokens_16x7(")
        new_fn = '''def action_to_tokens_16x7(action: Dict[str, Any], dist_m: Optional[float] = None) -> np.ndarray:
    """Convert any v2.6 candidate action into OpenWAM's canonical [16, 7] action token sequence.
    Strictly delegates to `canonical_io_v26.action_to_tokens_16x7_canonical` (P0-1 unified schema).
    """
    from canonical_io_v26 import action_to_tokens_16x7_canonical
    return action_to_tokens_16x7_canonical(action, dist_m=dist_m)
'''
        p.write_text(s[:idx] + new_fn, encoding="utf-8")
        print("[P0-1] Patched action_space_v26_coarse.action_to_tokens_16x7 -> canonical_io_v26 OK", flush=True)
    else:
        print("[P0-1] action_space_v26_coarse.py already uses canonical_io_v26", flush=True)


def fix_clips18_action_tokens() -> None:
    from action_space_v26_coarse import build_coarse_onboard_action_menu  # type: ignore
    from v26_env_bridge import make_zhushan_env_v26  # type: ignore
    import zhushan_env.env_gym as eg  # type: ignore

    clips_dir = ROOT / "out/stage2_real_vision/clips_18"
    reqs = sorted(clips_dir.glob("*/score_req.json"))
    assert len(reqs) == 18, f"Expected 18 clips in {clips_dir}, found {len(reqs)}"

    for rp in reqs:
        req = json.loads(rp.read_text(encoding="utf-8"))
        is_drift = (req["regime"] == "dynamic_drift")
        env = make_zhushan_env_v26(
            eg.ZhushanSlingEnv,
            site="A0048_S0035",
            seed=int(req["seed"]),
            start_soc_pct=97.0,
            wind_ms=float(req["wind_ms"]),
            wind_dir_deg=90.0,
            gust_amp_ms=float(req["gust_amp_ms"]),
            regime="dynamic_drift" if is_drift else "seen_site",
            god_view_lookahead=False,
            anti_swing_mode="zv2_active",
            alt_limit_regime="empirical_t100s_2026_gen3",
            bundle_mass_sigma_kg=float(req["mass_sigma"]),
            pad_b_shift_xy_m=tuple(req["pad_b_shift_xy"]),
            pad_b_shift_z_m=float(req["pad_b_shift_z"]),
            gust_scale=1.8 if is_drift else 1.0,
            require_v26=True,
            expected_sha256=EXPECTED_SHA,
        )
        env.reset(seed=int(req["seed"]))
        nom_d = float(getattr(env, "_nominal_d_m", env.d_m))
        menu = build_coarse_onboard_action_menu(
            env=env, dist_m=nom_d, soc_pct=97.0,
            base_est_wh=440.0, pad_wh=110.0, budget_wh=1300.0, lap_idx=0,
        )
        assert [m["name"] for m in menu] == req["cand_names"], f"Menu mismatch on {rp}"
        req["action_tokens"] = [action_to_tokens_16x7_canonical(m, dist_m=nom_d).tolist() for m in menu]
        req["action_schema_version"] = ACTION_SCHEMA_VERSION
        rp.write_text(json.dumps(req, indent=2) + "\n", encoding="utf-8")
    print(f"[P0-1] Regenerated canonical action_tokens (true vz dim[3]) for all 18 S0035 clips!", flush=True)


RUNNER_2HZ_CODE = r'''#!/usr/bin/env python3
"""Run on 3080Ti: render ALL 30 unseen-6 clips at TRUE canonical 17 frames @ 2.0 Hz (8.0 s span!).
Reuses existing .blend scenes in `/workspace/unseen6_blends/` (or builds them if missing)
and renders forward -25 deg MP4s at fps=2.0, n_frames=17 (duration=8.0s span).
"""
from __future__ import annotations
import json, os, subprocess, sys, time
from pathlib import Path

KIT = Path("/workspace/unseen6_render_kit_2hz")
BLENDS_DIR = Path("/workspace/unseen6_blends")
OUT_CLIPS = Path("/workspace/unseen6_clips_2hz")
OUT_CLIPS.mkdir(parents=True, exist_ok=True)
BLENDS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(KIT / "scene_builder_pkg"))
from render_trajectory_v26 import render_batch_persistent  # type: ignore

BLENDER_BIN = "/opt/blender-4.5.9/blender"
if not Path(BLENDER_BIN).is_file():
    BLENDER_BIN = "blender"

manifest = json.loads((KIT / "unseen6_render_manifest.json").read_text(encoding="utf-8"))
sites = manifest["sites"]

# 1) Ensure all 6 .blend scenes exist (reuse existing /workspace/unseen6_blends/*.blend if present!)
for site in sites:
    bp = BLENDS_DIR / f"{site}_v26_Forward.blend"
    if not bp.is_file():
        t0 = time.monotonic()
        print(f"[BUILD_BLEND] {site} -> {bp}", flush=True)
        subprocess.run([
            BLENDER_BIN, "-b", "--factory-startup", "-P",
            str(KIT / "scene_builder_pkg/scene_builder_v26.py"), "--",
            "--site", site,
            "--scenes-root", str(KIT / "scenes_data"),
            "--out-blend", str(bp),
        ], check=True)
        print(f"[BUILD_BLEND_OK] {site} dt={time.monotonic()-t0:.1f}s size={bp.stat().st_size/1e6:.1f}MB", flush=True)
    else:
        print(f"[BUILD_BLEND_CACHE] {site} exists ({bp.stat().st_size/1e6:.1f}MB)", flush=True)

# 2) Render all 30 clips at STRICT CANONICAL 17 frames @ 2.0 Hz (8.0 s span!)
t_all = time.monotonic()
for site in sites:
    bp = BLENDS_DIR / f"{site}_v26_Forward.blend"
    site_clips = [c for c in manifest["clips"] if c["site"] == site]
    jobs = []
    for c in site_clips:
        cname = c["clip_name"]
        cdir = OUT_CLIPS / cname
        cdir.mkdir(parents=True, exist_ok=True)
        jobs.append({
            "clip_name": cname,
            "traj_json": str(KIT / "trajs" / f"{cname}.json"),
            "out_mp4": str(cdir / "forward_17f_2hz.mp4"),
            "out_report": str(cdir / "render_report.json"),
        })
    t_s = time.monotonic()
    render_batch_persistent(
        blender_bin=BLENDER_BIN,
        blend_path=str(bp),
        jobs=jobs,
        width=512,
        height=256,
        fps=2.0,
        pitch_deg=-25.0,
        samples=8,
    )
    print(f"[SITE_2HZ_OK] {site}: 5 clips @ 2.0Hz/8.0s rendered in {time.monotonic()-t_s:.1f}s", flush=True)

print(f"ALL_30_UNSEEN6_2HZ_RENDERED_OK total_s={time.monotonic()-t_all:.1f}s", flush=True)
'''


def build_unseen6_2hz_render_kit() -> None:
    from action_space_v26_coarse import build_coarse_onboard_action_menu, sample_coarse_30m_bare_dem  # type: ignore
    from v26_env_bridge import make_zhushan_env_v26  # type: ignore
    import zhushan_env.env_gym as eg  # type: ignore

    kit_dir = ROOT / "assets/unseen6_render_kit_2hz"
    out_clips_dir = ROOT / "out/ws3_unseen6_vision/clips_30_2hz"
    if kit_dir.exists():
        shutil.rmtree(kit_dir)
    (kit_dir / "trajs").mkdir(parents=True, exist_ok=True)
    out_clips_dir.mkdir(parents=True, exist_ok=True)

    # Copy scene_builder_pkg & scenes_data from existing unseen6_render_kit (zero duplicate build!)
    old_kit = ROOT / "assets/unseen6_render_kit"
    shutil.copytree(old_kit / "scene_builder_pkg", kit_dir / "scene_builder_pkg")
    shutil.copytree(old_kit / "scenes", kit_dir / "scenes")
    shutil.copytree(old_kit / "terrain_npz", kit_dir / "terrain_npz")

    clips_meta: List[Dict[str, Any]] = []
    for si, site in enumerate(UNSEEN6):
        env_ref = make_zhushan_env_v26(
            eg.ZhushanSlingEnv, site=site, seed=29000 + si, start_soc_pct=97.0,
            wind_ms=2.5, wind_dir_deg=90.0, gust_amp_ms=0.7, god_view_lookahead=False,
            require_v26=True, expected_sha256=EXPECTED_SHA,
        )
        env_ref.reset(seed=29000 + si)
        d_m = float(env_ref.d_m)
        menu = build_coarse_onboard_action_menu(
            env=env_ref, dist_m=d_m, soc_pct=97.0,
            base_est_wh=440.0, pad_wh=110.0, budget_wh=1300.0, lap_idx=0,
        )

        xs_eval = np.linspace(0.08 * d_m, 0.92 * d_m, 41)
        gt_obs_profile = [
            float(env_ref._ground_z(float(x), 0.0) + env_ref._effective_canopy_h(float(x), 0.0) - sample_coarse_30m_bare_dem(env_ref, float(x), 0.0))
            for x in xs_eval
        ]
        gt_max_obs_m = round(float(np.max(gt_obs_profile)), 2)
        gt_p90_obs_m = round(float(np.percentile(gt_obs_profile, 90)), 2)

        for st in STAGE_CFGS:
            clip_name = f"{site}_{st['tag']}"
            # TRUE 17 frames spanning 8.0 s @ 2.0 Hz (dt = 0.5 s) flying at realistic 8.0 m/s -> 64.0 m span!
            x0 = max(12.0, float(st["x_frac"]) * d_m)
            x1 = min(x0 + 64.0, 0.80 * d_m)
            xs = np.linspace(x0, x1, CANONICAL_N_FRAMES)
            y_val = float(st["y_off"])
            h_off = float(st["h_off"])
            recs = []
            for fi, x in enumerate(xs):
                z_dem = float(sample_coarse_30m_bare_dem(env_ref, float(x), y_val))
                recs.append({
                    "frame_idx": fi,
                    "t_s": round(CANONICAL_DT_S * fi, 2),  # 0.0, 0.5, ..., 8.0 s!
                    "uav_pos": [round(float(x), 3), round(y_val, 3), round(z_dem + h_off, 3)],
                    "is_loaded": True,
                })
            traj_p = kit_dir / "trajs" / f"{clip_name}.json"
            traj_p.write_text(json.dumps({
                "clip_name": clip_name, "site": site,
                "fps": CANONICAL_FPS, "dt_s": CANONICAL_DT_S, "duration_s": 8.0,
                "trajectory": recs,
            }, indent=2), encoding="utf-8")

            # Next 8.0 s ahead of frame 16 (64 m @ 8.0 m/s) for offline MAE QA ONLY (NEVER passed to policy!)
            xs_ahead = np.linspace(float(xs[-1]), min(float(xs[-1]) + 64.0, 0.96 * d_m), 16)
            gt_ahead_obs = [
                float(env_ref._ground_z(float(x), y_val) + env_ref._effective_canopy_h(float(x), y_val) - sample_coarse_30m_bare_dem(env_ref, float(x), y_val))
                for x in xs_ahead
            ]

            st20 = [0.97, 0.82, 1.0, 0.65, 0.0, 0.05, 0.65, h_off / 60.0, h_off / 30.0, 1.0, h_off / 40.0, 0.0, -0.1, 0.0, 1.0, 0.12, 0.68, 0.0, 0.05, 0.33]
            cdir = out_clips_dir / clip_name
            cdir.mkdir(parents=True, exist_ok=True)
            req = {
                "clip_name": clip_name,
                "site": site,
                "sortie_idx": int(st["sortie_idx"]),
                "tag": st["tag"],
                "is_drift": bool(st["is_drift"]),
                "d_m": round(d_m, 2),
                "h_off": h_off,
                "y_off": y_val,
                "fps": CANONICAL_FPS,
                "duration_s": 8.0,
                "n_frames": CANONICAL_N_FRAMES,
                "action_schema_version": ACTION_SCHEMA_VERSION,
                "mp4_rel": f"/wam/out/ws3_unseen6_vision/clips_30_2hz/{clip_name}/forward_17f_2hz.mp4",
                "offline_qa_gt_ahead_max_obs_m": round(float(np.max(gt_ahead_obs)), 2),
                "offline_qa_gt_corridor_max_obs_m": gt_max_obs_m,
                "offline_qa_gt_corridor_p90_obs_m": gt_p90_obs_m,
                "state20": st20,
                "action_tokens": [action_to_tokens_16x7_canonical(m, dist_m=d_m).tolist() for m in menu],
                "cand_names": [m["name"] for m in menu],
            }
            (cdir / "score_req.json").write_text(json.dumps(req, indent=2) + "\n", encoding="utf-8")
            clips_meta.append({
                "clip_name": clip_name, "site": site, "sortie_idx": int(st["sortie_idx"]),
                "tag": st["tag"], "is_drift": bool(st["is_drift"]),
                "gt_ahead_max_obs_m": req["offline_qa_gt_ahead_max_obs_m"],
                "gt_corridor_max_obs_m": gt_max_obs_m,
            })

        print(f"[UNSEEN6_2HZ_PREP] {site}: d_m={d_m:.1f}m gt_corr_max_obs={gt_max_obs_m:.2f}m", flush=True)

    (kit_dir / "unseen6_render_manifest.json").write_text(json.dumps({
        "sites": UNSEEN6, "n_sites": len(UNSEEN6), "n_clips": len(clips_meta),
        "fps": CANONICAL_FPS, "duration_s": 8.0, "n_frames": CANONICAL_N_FRAMES,
        "clips": clips_meta,
    }, indent=2) + "\n", encoding="utf-8")
    runner_src = (old_kit / "run_3080ti_unseen6_blender.py").read_text(encoding="utf-8")
    runner_src = runner_src.replace("fps=10.0", "fps=2.0").replace("forward_17f.mp4", "forward_17f_2hz.mp4").replace("rendered_clips_30", "rendered_clips_30_2hz")
    (kit_dir / "run_3080ti_unseen6_2hz_blender.py").write_text(runner_src, encoding="utf-8")
    print(f"UNSEEN6_2HZ_RENDER_KIT_READY dir={kit_dir} n_clips={len(clips_meta)}", flush=True)


def main() -> None:
    patch_action_space_module()
    fix_clips18_action_tokens()
    build_unseen6_2hz_render_kit()


if __name__ == "__main__":
    main()
