#!/usr/bin/env python3
"""Render genuine 3080Ti Blender 4.5.9 LTS forward -25 deg 17-frame videos across ALL 6 Unseen Mountain Sites.

ZERO 1m CHM in approach trajectories (strictly Coarse-30m-DEM ONLY!).
Renders 6 unseen sites x (3 nominal seeds + 1 S4 drift +25m/+20m) = 24 real-vision clips.
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, "/data/wam_v26_gpu016/zhushan_env_iso")
sys.path.insert(0, "/data/wam_v26_gpu016/src")

from action_space_v26_coarse import (  # type: ignore
    action_to_tokens_16x7,
    build_coarse_onboard_action_menu,
    sample_coarse_30m_bare_dem,
)
from v26_env_bridge import make_zhushan_env_v26  # type: ignore
from zhushan_render_client import RenderClient  # type: ignore
import zhushan_env.env_gym as eg  # type: ignore

OUT_DIR = Path("/data/wam_v26_gpu016/out/stage2_real_vision/clips")
EXPECTED_SHA = "b6c56f1a5ce5234acc29b5e7bbd7f758a477178759ea45deb8767d4e1c50e4ab"
UNSEEN6 = ["A0034_S0148", "A0048_S0015", "A0058_S0019", "A0058_S0167", "A0060_S0047", "A0061_S0057"]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cli = RenderClient(os.environ["RENDER_API_URL"], api_key=os.environ["RENDER_API_KEY"])
    t_all = time.monotonic()
    manifest = []

    for si, site in enumerate(UNSEEN6):
        env_ref = make_zhushan_env_v26(
            eg.ZhushanSlingEnv, site=site, seed=27000 + si, start_soc_pct=97.0,
            wind_ms=2.0, wind_dir_deg=90.0, gust_amp_ms=0.5, god_view_lookahead=False,
            require_v26=True, expected_sha256=EXPECTED_SHA,
        )
        env_ref.reset(seed=27000 + si)
        d_m = float(env_ref.d_m)
        menu = build_coarse_onboard_action_menu(
            env=env_ref, dist_m=d_m, soc_pct=97.0,
            base_est_wh=440.0, pad_wh=110.0, budget_wh=1300.0, lap_idx=0,
        )

        # 3 nominal seeds + 1 S4 drift (+18.0, +17.5, +20.0) per unseen site
        cfgs = [
            ("nom_s0", 27100 + si * 10 + 0, 0.0, 21.5, False),
            ("nom_s1", 27100 + si * 10 + 1, -4.0, 23.0, False),
            ("nom_s2", 27100 + si * 10 + 2, 4.0, 20.0, False),
            ("drift_s4", 27100 + si * 10 + 4, 8.0, 22.0, True),
        ]
        for tag, seed, y_off, h_off, is_drift in cfgs:
            clip_name = f"{site}_{tag}"
            clip_dir = OUT_DIR / clip_name
            req_p = clip_dir / "score_req.json"
            if req_p.is_file() and list(clip_dir.glob("*.mp4")):
                print(f"[SKIP] {clip_name} already rendered", flush=True)
                manifest.append({"clip": clip_name, "site": site, "tag": tag, "seed": seed, "is_drift": is_drift})
                continue

            t0 = time.monotonic()
            xs = np.linspace(max(12.0, 0.06 * d_m), min(150.0, 0.50 * d_m), 9)
            ts = np.linspace(0.0, 8.0, 9)
            wps = []
            for t_s, x in zip(ts, xs):
                y_use = y_off + (9.0 if is_drift else 0.0)
                z_dem = float(sample_coarse_30m_bare_dem(env_ref, float(x), float(y_use)))
                wps.append({
                    "t_s": round(float(t_s), 2),
                    "x": round(float(x), 2),
                    "y": round(float(y_use), 2),
                    "z": round(z_dem + h_off, 2),
                    "load_kg": 82.0,
                })

            res = cli.render_rollout(
                waypoints=wps,
                out_dir=clip_dir,
                scene_id=site,
                camera={"width": 320, "height": 180, "fps": 2.0},
                sync=True,
                cleanup_remote=True,
            )
            assert res.mp4_path is not None and res.mp4_path.is_file(), f"Missing mp4 for {clip_name}"
            dt = time.monotonic() - t0

            st20 = [0.97, 0.82, 1.0, 0.65, 0.0, 0.05, 0.65, h_off / 60.0, h_off / 30.0, 1.0, h_off / 40.0, 0.0, -0.1, 0.0, 1.0, 0.12, 0.68, 0.0, 0.05, 0.33]
            req_p.write_text(json.dumps({
                "clip": clip_name, "site": site, "tag": tag, "seed": seed, "is_drift": is_drift,
                "d_m": round(d_m, 2),
                "mp4_rel": f"/wam/out/stage2_real_vision/clips/{clip_name}/{res.mp4_path.name}",
                "state20": st20,
                "action_tokens": [action_to_tokens_16x7(c).tolist() for c in menu],
                "cand_names": [c["name"] for c in menu],
            }, indent=2), encoding="utf-8")
            manifest.append({"clip": clip_name, "site": site, "tag": tag, "seed": seed, "is_drift": is_drift, "render_s": round(dt, 2)})
            print(f"[3080TI_UNSEEN6] {len(manifest):2d}/24 {clip_name:24s} dt={dt:5.1f}s mp4={res.mp4_path.name}", flush=True)

    (OUT_DIR.parent / "clips_manifest.json").write_text(json.dumps({
        "n_clips": len(manifest),
        "n_sites": len(UNSEEN6),
        "sites": UNSEEN6,
        "elapsed_s": round(time.monotonic() - t_all, 1),
        "clips": manifest,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"ALL_24_UNSEEN6_CLIPS_RENDERED_OK in {time.monotonic()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
