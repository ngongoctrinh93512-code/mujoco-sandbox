#!/usr/bin/env python3
"""F49 Strength 1: Same-Initial-State Counterfactual Action Forking Verification.

For fixed identical initial visual & ego states (from genuine 3080Ti clips):
  - Forks candidate actions across route altitudes (21.5m / 26.5m / 30.0m) x payload masses
    (60 kg / 70 kg / 80 kg / 90 kg) -> 12 counterfactual branches from the EXACT SAME initial state!
  - Runs REAL 500 Hz MuJoCo v2.6 ground-truth simulation for every branch to measure true
    canopy clearance, loaded swing, cable tension, energy, and safety utility.
  - Runs our real 5.031B WAM-5B-DiT on the exact same forked branches to measure:
      * Same-Initial-State Pairwise AUC (ranking safer/better actions from the SAME visual input!)
      * Empirical-Bernstein LCB (`EB-LCB`)
      * Shared-Future Tie Check (`shared == 50.0%` exact ties)
      * Latent Bifurcation Distance `||z_fut(a_i) - z_fut(a_j)||_2` across routes & masses
      * Decoded RGB Counterfactual Difference Heatmaps (`|RGB(a_i) - RGB(a_j)|`) via Wan2.2 VAE!
  - Also computes Real-Flight vs MuJoCo-Replay time & energy alignment table (F49 Strength 3).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

# Phase 1 (CPU MuJoCo) or Phase 2 (GPU 5B-DiT) controlled by --phase
EXPECTED_SHA = "b6c56f1a5ce5234acc29b5e7bbd7f758a477178759ea45deb8767d4e1c50e4ab"


def _run_branch_mujoco(job: Dict[str, Any]) -> Dict[str, Any]:
    sys.path.insert(0, "/data/wam_v26_gpu016/zhushan_env_iso")
    sys.path.insert(0, "/data/wam_v26_gpu016/src")
    from action_space_v26_coarse import build_coarse_onboard_action_menu
    from eval_stage2_3080ti_closedloop import compute_accounting, make_climb_energy_aware_policy, smooth_z
    from v26_env_bridge import make_zhushan_env_v26
    import zhushan_env.env_gym as eg

    env = make_zhushan_env_v26(
        eg.ZhushanSlingEnv,
        site="A0048_S0035",
        seed=int(job["seed"]),
        start_soc_pct=97.0,
        wind_ms=float(job["wind_ms"]),
        wind_dir_deg=90.0,
        gust_amp_ms=float(job["gust_amp_ms"]),
        regime="seen_site",
        god_view_lookahead=False,
        anti_swing_mode="zv2_active",
        alt_limit_regime="empirical_t100s_2026_gen3",
        bundle_mass_sigma_kg=0.0,
        pad_b_shift_xy_m=(0.0, 0.0),
        pad_b_shift_z_m=0.0,
        gust_scale=1.0,
        require_v26=True,
        expected_sha256=EXPECTED_SHA,
    )
    env.reset(seed=int(job["seed"]))
    nom_d = float(getattr(env, "_nominal_d_m", env.d_m))
    menu = build_coarse_onboard_action_menu(env, dist_m=nom_d, soc_pct=97.0, base_est_wh=440.0, pad_wh=110.0, budget_wh=1300.0, lap_idx=0)
    cand = dict(menu[int(job["base_menu_idx"])])
    cand["kg"] = float(job["mass_kg"])
    pull = float(job["pull_m"])
    zs = smooth_z(np.asarray(cand["zs_world"], dtype=float) + pull)
    ys = list(cand["ys"])
    wps = [[float(nom_d * k / 12.0), float(ys[12 - k]), float(zs[12 - k])] for k in range(1, 12)]
    h_use = float(cand.get("liftoff_h_margin_m", 21.5)) + pull

    pol = make_climb_energy_aware_policy(
        env=env, payload_kg=float(job["mass_kg"]), v_loaded=float(cand["speed"]),
        h_use=h_use, wps=wps, vis_pull_m=pull, start_soc_pct=97.0, min_safe_end_soc_pct=16.5,
    )
    raw = env.run_episode(pol, telemetry_hz=2.0, seed=int(job["seed"]))
    acc = compute_accounting(raw)
    # Composite physical branch utility: safe clearance + low swing + throughput
    u_true = (1.0 if acc["safe_pass"] else 0.0) * (0.5 + 0.5 * min(1.0, acc["kg_per_h_schemeA"] / 1500.0)) + 0.03 * max(-10.0, min(10.0, acc["min_canopy_clr_m"]))
    return {**job, **acc, "true_branch_utility": round(float(u_true), 4)}


def run_mujoco_phase(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = Path("/data/wam_v26_gpu016/out/stage2_real_vision/clips_18")
    init_clips = ["nom_00", "nom_03", "ridge_00", "ridge_02"]
    # 3 route height tiers x 4 payload masses {60, 70, 80, 90} kg = 12 forked branches per initial state (48 total!)
    route_specs = [
        ("low_nom21", 0, 0.0),    # coarse_blind_nom_82 base (h=21.5)
        ("mid_h26",   7, 6.0),    # pilot_high26_asym_82 + 6m
        ("high_h30",  8, 11.0),   # pilot_high30_gust90_78 + 11m
    ]
    masses = [60.0, 70.0, 80.0, 90.0]

    jobs = []
    for cname in init_clips:
        req = json.loads((clips_dir / cname / "score_req.json").read_text(encoding="utf-8"))
        for rtag, midx, pull_m in route_specs:
            for mass in masses:
                jobs.append({
                    "init_clip": cname,
                    "mp4_rel": req["mp4_rel"],
                    "seed": int(req["seed"]),
                    "wind_ms": float(req["wind_ms"]),
                    "gust_amp_ms": float(req["gust_amp_ms"]),
                    "route_tag": rtag,
                    "base_menu_idx": midx,
                    "pull_m": pull_m,
                    "mass_kg": mass,
                    "branch_id": f"{cname}__{rtag}__{int(mass)}kg",
                })

    t0 = time.monotonic()
    print(f"[F49_FORK_MUJOCO] Simulating {len(jobs)} same-initial-state counterfactual branches across 24 workers...", flush=True)
    with ProcessPoolExecutor(max_workers=24) as ex:
        rows = list(ex.map(_run_branch_mujoco, jobs))

    # Also compute Real-Flight vs MuJoCo-Replay time & energy alignment table from full_v26
    win_p = Path("/data/wam_v26_gpu016/data/full_v26/full_v26_windows.jsonl")
    rf_soc_drops, rf_vxy, rf_loads = [], [], []
    with win_p.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i % 10 != 0:
                continue
            w = json.loads(line)
            rf_soc_drops.append(float(w["fut_soc_drop_pct"]))
            rf_vxy.append(float(w["fut_dist_m"]) / 8.0)
            rf_loads.append(float(w["fut_load_kg"]))

    safe_sim = [r for r in rows if r["safe_pass"]]
    align = {
        "real_flight_v26_sample_windows": len(rf_soc_drops),
        "real_flight_mean_speed_ms": round(float(np.mean(rf_vxy)), 2),
        "real_flight_mean_load_kg": round(float(np.mean(rf_loads)), 2),
        "real_flight_mean_soc_drop_per_8s_pct": round(float(np.mean(rf_soc_drops)), 3),
        "mujoco_v26_safe_branches": len(safe_sim),
        "mujoco_v26_mean_energy_per_lap_wh": round(float(np.mean([r["energy_wh"] / max(r["laps"], 1) for r in safe_sim])), 1) if safe_sim else 0.0,
        "mujoco_v26_mean_time_per_lap_s": round(float(np.mean([(r["total_time_s"] - 120.0) / max(r["laps"], 1) for r in safe_sim])), 1) if safe_sim else 0.0,
    }

    (out_dir / "f49_mujoco_fork_branches.json").write_text(
        json.dumps({"n_branches": len(rows), "elapsed_s": round(time.monotonic() - t0, 1), "alignment": align, "branches": rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"F49_MUJOCO_FORK_DONE n={len(rows)} dt={time.monotonic()-t0:.1f}s safe={len(safe_sim)}/{len(rows)}", flush=True)


def run_gpu_phase(out_dir: Path, dit5b_dir: Path, wan5b_dir: Path) -> None:
    import cv2
    import torch
    from PIL import Image, ImageDraw
    sys.path.insert(0, "/wam/src")
    from score_stage2_18clips_gpu import load_clip_latents
    from train_eval_stage1_v26_v3 import EGO_IDX, empirical_bernstein_lcb
    from vae_encode_v26 import CleanWanVAE
    from wam_dit5b_v26 import Wan5BWorldActionModel
    from train_f49_dual_physics_stage2b import PureFutureSlingRiskHead

    device = torch.device("cuda:0")
    doc = json.loads((out_dir / "f49_mujoco_fork_branches.json").read_text(encoding="utf-8"))
    branches = doc["branches"]

    by_init: Dict[str, List[Dict[str, Any]]] = {}
    for b in branches:
        by_init.setdefault(b["init_clip"], []).append(b)

    vae = CleanWanVAE(device="cuda:0", dtype=torch.bfloat16)
    clips_dir = Path("/wam/out/stage2_real_vision/clips_18")
    lat_cache = {}
    req_cache = {}
    for cname in by_init:
        req = json.loads((clips_dir / cname / "score_req.json").read_text(encoding="utf-8"))
        req_cache[cname] = req
        lat_cache[cname] = load_clip_latents(vae, req["mp4_rel"])

    ck = torch.load(dit5b_dir / "wam_dit5b_lora.pt", map_location="cpu", weights_only=False)
    model = Wan5BWorldActionModel(
        model_dir=wan5b_dir, device="cuda:0", dtype=torch.bfloat16,
        lora_r=int(ck["lora_r"]), lora_alpha=float(ck["lora_alpha"]),
        lora_dropout=0.0, include_ffn_lora=bool(ck.get("include_ffn_lora", False)),
        grad_checkpoint=False, ode_steps_eval=int(ck.get("ode_steps_eval", 2)),
    )
    model.load_trainable_state_dict(ck["trainable_state_dict"])
    sling_head = None
    if ck.get("has_sling_head") and "sling_head_state_dict" in ck:
        sling_head = PureFutureSlingRiskHead(future_dim=256, hidden=128).to(device)
        sling_head.load_state_dict(ck["sling_head_state_dict"])
        sling_head.eval()
    model.eval()

    q90 = float(json.loads((dit5b_dir / "conformal_calibration.json").read_text(encoding="utf-8"))["q90_under_m"])

    pair_right = pair_total = shared_ties = 0
    eb_gains = []
    lat_bifurc_route, lat_bifurc_mass = [], []
    diff_pngs = []

    with torch.no_grad():
        for ci, (cname, blist) in enumerate(sorted(by_init.items())):
            req = req_cache[cname]
            h5, r1, _ = lat_cache[cname]
            n = len(blist)
            ego = torch.tensor([req["state20"][j] for j in EGO_IDX], dtype=torch.float32, device=device)[None].expand(n, -1)
            acts = []
            h_effs = []
            for b in blist:
                tok = np.asarray(req["action_tokens"][int(b["base_menu_idx"])], dtype=np.float32).copy()
                # Inject exact counterfactual payload mass (dim 0 = kg/72) and altitude pull (dim 4 = h/30)
                tok[:, 0] = float(b["mass_kg"]) / 72.0
                tok[:, 4] = tok[:, 4] + float(b["pull_m"]) / 30.0
                acts.append(tok)
                h_effs.append(float(np.min(tok[:, 4]) * 30.0))
            act_t = torch.tensor(np.stack(acts, 0), dtype=torch.float32, device=device)

            pf, yf = model.predict_future(r1.expand(n, -1, -1, -1, -1), h5.expand(n, -1, -1, -1, -1), True, ego, act_t, n_steps=4)
            ro = model.risk_head(yf)
            q_pred = model.ret_head(ro["fused_fut"]).cpu().numpy()
            mo_pred = (ro["risk3"][:, 1] * 10.0).cpu().numpy()

            # Dual-Physics MPC score per branch using model's OWN predicted canopy H_obs + q90 AND pure-future sling risk
            pred_clr = np.asarray(h_effs) - 17.0 - np.maximum(0.0, mo_pred + q90)
            masses_a = np.array([b["mass_kg"] for b in blist], dtype=np.float64)
            sling_pen = np.zeros_like(masses_a)
            if sling_head is not None:
                sl_o = sling_head(yf)
                ten_p = torch.sigmoid(sl_o["tension_viol_logit"]).cpu().numpy()
                sw_p = torch.sigmoid(sl_o["swing_viol_logit"]).cpu().numpy()
                sling_pen = 1.6 * ten_p * np.maximum(0.0, (masses_a - 78.0) / 12.0) + 0.8 * sw_p
            branch_score = np.where(pred_clr >= 3.0, 2.0, pred_clr - 3.0) + 0.5 * q_pred + 0.5 * (masses_a / 90.0) - sling_pen

            # Shared-future exact tie check on same initial state
            yf_sh = yf.mean(dim=0, keepdim=True).expand_as(yf)
            q_sh = model.ret_head(model.risk_head(yf_sh)["fused_fut"]).cpu().numpy()

            # Latent bifurcation distances: route change (low_nom21 vs high_h30 at 80kg) & mass change (60kg vs 90kg at high_h30)
            idx_low80 = next(i for i, b in enumerate(blist) if b["route_tag"] == "low_nom21" and b["mass_kg"] == 80.0)
            idx_hi80 = next(i for i, b in enumerate(blist) if b["route_tag"] == "high_h30" and b["mass_kg"] == 80.0)
            idx_hi60 = next(i for i, b in enumerate(blist) if b["route_tag"] == "high_h30" and b["mass_kg"] == 60.0)
            idx_hi90 = next(i for i, b in enumerate(blist) if b["route_tag"] == "high_h30" and b["mass_kg"] == 90.0)

            d_route = float(torch.sqrt(torch.mean((pf[idx_hi80].float() - pf[idx_low80].float()) ** 2)).item())
            d_mass = float(torch.sqrt(torch.mean((pf[idx_hi90].float() - pf[idx_hi60].float()) ** 2)).item())
            lat_bifurc_route.append(d_route)
            lat_bifurc_mass.append(d_mass)

            # Same-initial-state pairwise ranking over all branch pairs with clear ground-truth gap
            for i in range(n):
                for j in range(i + 1, n):
                    du = blist[i]["true_branch_utility"] - blist[j]["true_branch_utility"]
                    if abs(du) < 0.15:
                        continue
                    ds = branch_score[i] - branch_score[j]
                    pair_total += 1
                    if ds * du > 0:
                        pair_right += 1
                    if abs(q_sh[i] - q_sh[j]) < 1e-12:
                        shared_ties += 1
                    chosen_u = blist[i]["true_branch_utility"] if ds >= 0 else blist[j]["true_branch_utility"]
                    rand_u = 0.5 * (blist[i]["true_branch_utility"] + blist[j]["true_branch_utility"])
                    eb_gains.append(chosen_u - rand_u)

            # Save decoded RGB counterfactual difference heatmap PNG for first 2 initial states!
            if ci < 2:
                last_obs = h5[:, :, -1:].float()
                rgb_low = (vae.decode(torch.cat([last_obs, pf[idx_low80 : idx_low80 + 1].float()], dim=2))[0, 1:].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                rgb_hi = (vae.decode(torch.cat([last_obs, pf[idx_hi80 : idx_hi80 + 1].float()], dim=2))[0, 1:].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                diff_abs = np.abs(rgb_hi.astype(np.float32) - rgb_low.astype(np.float32)).mean(axis=-1)
                diff_norm = np.clip(diff_abs * 8.0, 0, 255).astype(np.uint8)

                H, W = 128, 256
                hdr_h = 24
                grid = Image.new("RGB", (4 * W, 3 * (H + hdr_h)), (18, 20, 24))
                draw = ImageDraw.Draw(grid)
                rows_viz = [
                    (f"[{cname}] Same-Init Branch A: low_nom21 (80kg) -> true_clr={blist[idx_low80]['min_canopy_clr_m']}m", [rgb_low[3], rgb_low[7], rgb_low[11], rgb_low[15]]),
                    (f"[{cname}] Same-Init Branch B: high_h30+11m (80kg) -> true_clr={blist[idx_hi80]['min_canopy_clr_m']}m", [rgb_hi[3], rgb_hi[7], rgb_hi[11], rgb_hi[15]]),
                    (f"Amplified 8x RGB Counterfactual Difference |B - A| (latent_RMSE={d_route:.4f}, mean_pix_MAE={float(diff_abs.mean()):.2f})", [cv2.cvtColor(cv2.applyColorMap(diff_norm[t], cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB) for t in (3, 7, 11, 15)]),
                ]
                for ri, (title, imgs) in enumerate(rows_viz):
                    y0 = ri * (H + hdr_h)
                    draw.text((8, y0 + 5), title, fill=(235, 240, 245))
                    for ci_img, im in enumerate(imgs):
                        grid.paste(Image.fromarray(im), (ci_img * W, y0 + hdr_h))
                out_png = out_dir / f"f49_same_init_cf_diff_{cname}.png"
                grid.save(out_png)
                diff_pngs.append(str(out_png))

    eb = empirical_bernstein_lcb(np.asarray(eb_gains, dtype=np.float64), delta=0.05)
    same_init_auc = round(100.0 * pair_right / max(pair_total, 1), 2)
    shared_auc = round(100.0 * (0.5 * shared_ties) / max(pair_total, 1), 2)
    summary = {
        "n_init_states": len(by_init),
        "n_counterfactual_branches": len(branches),
        "same_init_pairs": pair_total,
        "same_init_pairwise_auc_pct": same_init_auc,
        "same_init_eb_lcb": eb,
        "same_init_shared_auc_pct": shared_auc,
        "mean_latent_bifurcation_route_rmse": round(float(np.mean(lat_bifurc_route)), 5),
        "mean_latent_bifurcation_mass_rmse": round(float(np.mean(lat_bifurc_mass)), 5),
        "counterfactual_diff_pngs": diff_pngs,
        "real_vs_mujoco_alignment": doc["alignment"],
    }
    (out_dir / "f49_counterfactual_fork_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("F49_SAME_INIT_CF_FORK_DONE", json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["mujoco", "gpu"])
    ap.add_argument("--out-dir", default="/data/wam_v26_gpu016/out/f49_counterfactual")
    ap.add_argument("--dit5b-dir", default="/wam/out/dit5b_full")
    ap.add_argument("--wan5b-dir", default="/wam/assets/Wan2.2-TI2V-5B-BF16/transformer")
    args = ap.parse_args()
    if args.phase == "mujoco":
        run_mujoco_phase(Path(args.out_dir))
    else:
        run_gpu_phase(Path(args.out_dir), Path(args.dit5b_dir), Path(args.wan5b_dir))


if __name__ == "__main__":
    main()
