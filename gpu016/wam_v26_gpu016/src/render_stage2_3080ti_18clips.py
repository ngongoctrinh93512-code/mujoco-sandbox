#!/usr/bin/env python3
"""Render 18 genuine 3080Ti Blender 4.5.9 LTS 17-frame forward -25 deg clips on A0048_S0035:
  - 6 Nominal Corridor trials (held-out winds/seeds/approach angles)
  - 6 Dynamic Anchor-Drift trials (+25m XY / +20m Z Pad B drift + 1.8x gusts + sigma=7kg)
  - 6 Off-Center Ridge / Tall-Canopy Stress trials (unseen lateral offsets y in [-22m, +22m])
Strictly ZERO 1m CHM in approach trajectories (Coarse-30m-DEM ONLY!).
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

OUT_DIR = Path("/data/wam_v26_gpu016/out/stage2_real_vision/clips_18")
EXPECTED_SHA = "b6c56f1a5ce5234acc29b5e7bbd7f758a477178759ea45deb8767d4e1c50e4ab"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cli = RenderClient(os.environ["RENDER_API_URL"], api_key=os.environ["RENDER_API_KEY"])
    t_all = time.monotonic()

    env_ref = make_zhushan_env_v26(
        eg.ZhushanSlingEnv, site="A0048_S0035", seed=28000, start_soc_pct=97.0,
        wind_ms=2.0, wind_dir_deg=90.0, gust_amp_ms=0.5, god_view_lookahead=False,
        require_v26=True, expected_sha256=EXPECTED_SHA,
    )
    env_ref.reset(seed=28000)
    d_m = float(env_ref.d_m)
    menu = build_coarse_onboard_action_menu(
        env=env_ref, dist_m=d_m, soc_pct=97.0,
        base_est_wh=440.0, pad_wh=110.0, budget_wh=1300.0, lap_idx=0,
    )

    cfgs = []
    # 6 Nominal
    for k in range(6):
        cfgs.append({
            "name": f"nom_{k:02d}", "regime": "nominal", "seed": 28100 + k,
            "y_off": (-6.0, 0.0, 6.0, -3.0, 3.0, 0.0)[k],
            "h_off": (20.0, 21.5, 24.0, 19.0, 26.0, 22.5)[k],
            "x_start": 18.0 + 6.0 * k, "wind_ms": 2.0 + 0.5 * (k % 3),
            "gust_amp_ms": 0.6, "pad_b_shift_xy": [0.0, 0.0], "pad_b_shift_z": 0.0, "mass_sigma": 3.5,
        })
    # 6 Dynamic Drift (+25m XY / +20m Z + 1.8x gusts + sigma=7kg)
    for k in range(6):
        cfgs.append({
            "name": f"drift_{k:02d}", "regime": "dynamic_drift", "seed": 28200 + k,
            "y_off": (6.0, 10.0, 14.0, 8.0, 12.0, 16.0)[k],
            "h_off": (21.0, 23.0, 25.0, 19.5, 24.5, 22.0)[k],
            "x_start": 25.0 + 8.0 * k, "wind_ms": 2.5 + 0.5 * (k % 3),
            "gust_amp_ms": 1.1, "pad_b_shift_xy": [18.0, 17.5], "pad_b_shift_z": 20.0, "mass_sigma": 7.0,
        })
    # 6 Off-Center Ridge / Tall-Canopy Stress
    for k in range(6):
        cfgs.append({
            "name": f"ridge_{k:02d}", "regime": "offcenter_ridge", "seed": 28300 + k,
            "y_off": (-18.0, -12.0, 12.0, 18.0, -15.0, 15.0)[k],
            "h_off": (18.5, 20.5, 19.5, 22.0, 21.0, 23.5)[k],
            "x_start": 35.0 + 10.0 * k, "wind_ms": 2.2 + 0.4 * (k % 3),
            "gust_amp_ms": 0.8, "pad_b_shift_xy": [0.0, 0.0], "pad_b_shift_z": 0.0, "mass_sigma": 4.0,
        })

    manifest = []
    for idx, c in enumerate(cfgs, 1):
        cdir = OUT_DIR / c["name"]
        req_p = cdir / "score_req.json"
        if req_p.is_file() and list(cdir.glob("*.mp4")):
            manifest.append(c)
            continue
        t0 = time.monotonic()
        xs = np.linspace(c["x_start"], min(c["x_start"] + 125.0, 0.72 * d_m), 9)
        ts = np.linspace(0.0, 8.0, 9)
        wps = []
        for t_s, x in zip(ts, xs):
            z_dem = float(sample_coarse_30m_bare_dem(env_ref, float(x), float(c["y_off"])))
            wps.append({
                "t_s": round(float(t_s), 2), "x": round(float(x), 2),
                "y": round(float(c["y_off"]), 2), "z": round(z_dem + float(c["h_off"]), 2), "load_kg": 82.0,
            })
        res = cli.render_rollout(
            waypoints=wps, out_dir=cdir, scene_id="A0048_S0035",
            camera={"width": 320, "height": 180, "fps": 2.0}, sync=True, cleanup_remote=True,
        )
        assert res.mp4_path is not None and res.mp4_path.is_file()
        dt = time.monotonic() - t0
        h_off = float(c["h_off"])
        st20 = [0.97, 0.82, 1.0, 0.65, 0.0, 0.05, 0.65, h_off / 60.0, h_off / 30.0, 1.0, h_off / 40.0, 0.0, -0.1, 0.0, 1.0, 0.12, 0.68, 0.0, 0.05, 0.33]
        rec = dict(c)
        rec["mp4_rel"] = f"/wam/out/stage2_real_vision/clips_18/{c['name']}/{res.mp4_path.name}"
        rec["render_s"] = round(dt, 2)
        rec["state20"] = st20
        rec["action_tokens"] = [action_to_tokens_16x7(m).tolist() for m in menu]
        rec["cand_names"] = [m["name"] for m in menu]
        req_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        manifest.append({k: v for k, v in rec.items() if k not in ("action_tokens", "cand_names", "state20")})
        print(f"[3080TI_18] {idx:2d}/18 {c['name']:10s} ({c['regime']:15s}) dt={dt:5.1f}s mp4={res.mp4_path.name}", flush=True)

    (OUT_DIR.parent / "clips_18_manifest.json").write_text(json.dumps({
        "n_clips": len(manifest), "scene": "A0048_S0035",
        "elapsed_s": round(time.monotonic() - t_all, 1), "clips": manifest,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"ALL_18_3080TI_CLIPS_DONE in {time.monotonic()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
