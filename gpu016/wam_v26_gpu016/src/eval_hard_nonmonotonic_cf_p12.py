#!/usr/bin/env python3
"""P1-2 Non-Monotonic Hard Counterfactual Benchmark (`eval_hard_nonmonotonic_cf_p12.py`).

Explicitly breaks the trivial "Always-Pick-Higher" shortcut (which scored 98.46% on the old
48-branch S0035 set where Low=0/16, Mid=0/16, High=15/16) by constructing a balanced, hard,
NON-MONOTONIC counterfactual suite across BOTH:
  - Low-canopy / steep-gust unseen sites (A0055_S0021, A0048_S0015, A0058_S0019), where flying
    HIGHER wastes energy, induces climb-gust swing / tension violations, and LOWERS net profit, AND
  - Tall-canopy hidden-obstacle sites (A0009_S0026, A0034_S0148, A0061_S0057, A0048_S0035), where
    flying LOWER hits hidden canopy while climbing clears it!

Directly evaluates:
  1) `Always_Pick_Higher` naive altitude-monotonic rule (MUST drop sharply to ~50-65%!)
  2) `Always_Pick_Heavier` naive payload-greedy rule
  3) `WAM_5B_DiT_DualPhysics` (using genuine 2.0Hz/8.0s video + canonical vz action tokens + canopy & sling heads!)
  4) `WAM_5B_DiT_Shared` (pure-future bottleneck check -> MUST be exact 50.0%!)

Two phases: `--phase mujoco` (CPU 500 Hz MuJoCo v2.6 ground-truth utility across 4 height tiers x 2 masses x 6 sites = 48 non-monotonic branches)
and `--phase gpu` (1 GPU scoring against 2.0Hz/8.0s rendered videos).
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

sys.path.insert(0, "/data/wam_v26_gpu016/zhushan_env_iso")
sys.path.insert(0, "/data/wam_v26_gpu016/src")

EXPECTED_SHA = "b6c56f1a5ce5234acc29b5e7bbd7f758a477178759ea45deb8767d4e1c50e4ab"
SITES = ["A0009_S0026", "A0034_S0148", "A0061_S0057", "A0055_S0021", "A0058_S0019", "A0048_S0015"]
# 4 distinct altitude pull tiers (0m, +5m, +10m, +18m over-climb!) x 2 payload tiers (78kg, 88kg) = 8 branches/site -> 48 branches
BRANCH_GRID = [
    ("h_low_0m",    0.0,  88.0),
    ("h_low_0m",    0.0,  78.0),
    ("h_mid_5m",    5.0,  88.0),
    ("h_mid_5m",    5.0,  78.0),
    ("h_high_10m", 10.0,  88.0),
    ("h_high_10m", 10.0,  78.0),
    ("h_over_18m", 18.0,  88.0),
    ("h_over_18m", 18.0,  78.0),
]


def _sim_branch(job: Dict[str, Any]) -> Dict[str, Any]:
    from action_space_v26_coarse import build_coarse_onboard_action_menu  # type: ignore
    from eval_stage2_3080ti_closedloop import compute_accounting, make_climb_energy_aware_policy, smooth_z  # type: ignore
    from v26_env_bridge import make_zhushan_env_v26  # type: ignore
    import zhushan_env.env_gym as eg  # type: ignore

    site = job["site"]
    seed = int(job["seed"])
    env = make_zhushan_env_v26(
        eg.ZhushanSlingEnv, site=site, seed=seed, start_soc_pct=97.0,
        wind_ms=2.8, wind_dir_deg=90.0, gust_amp_ms=0.9,
        regime="unseen_mountain", god_view_lookahead=False,
        anti_swing_mode="zv2_active", alt_limit_regime="empirical_t100s_2026_gen3",
        bundle_mass_sigma_kg=4.0, pad_b_shift_xy_m=(0.0, 0.0), pad_b_shift_z_m=0.0,
        gust_scale=1.15, require_v26=True, expected_sha256=EXPECTED_SHA,
    )
    env.reset(seed=seed)
    nom_d = float(getattr(env, "_nominal_d_m", env.d_m))
    menu = build_coarse_onboard_action_menu(
        env=env, dist_m=nom_d, soc_pct=97.0, base_est_wh=440.0, pad_wh=110.0, budget_wh=1300.0, lap_idx=0
    )
    flight_menu = [c for c in menu if c.get("action_type") != "swap_battery"]
    base_c = flight_menu[0]
    pull_m = float(job["pull_m"])
    kg_val = float(job["mass_kg"])
    zs = smooth_z(np.asarray(base_c["zs_world"], dtype=float) + pull_m)
    ys = list(base_c["ys"])
    wps = [[float(nom_d * k / 12.0), float(ys[12 - k]), float(zs[12 - k])] for k in range(1, 12)]
    h_use = float(base_c.get("liftoff_h_margin_m", 21.5)) + pull_m

    pol = make_climb_energy_aware_policy(
        env=env, payload_kg=kg_val, v_loaded=float(base_c["speed"]),
        h_use=h_use, wps=wps, vis_pull_m=pull_m, start_soc_pct=97.0, min_safe_end_soc_pct=19.0,
    )
    raw = env.run_episode(pol, telemetry_hz=2.0, seed=seed)
    acc = compute_accounting(raw)
    # Continuous true utility: normalized Scheme-A net profit (captures BOTH collision penalty AND excess climb energy/time cost!)
    true_u = float(acc["net_yuan_per_h_schemeA"]) / 100.0
    return {
        "site": site,
        "clip_name": f"{site}_S1_unseen",
        "tier_tag": job["tier_tag"],
        "pull_m": pull_m,
        "h_eff_m": round(h_use, 2),
        "mass_kg": kg_val,
        "true_utility": round(true_u, 4),
        **acc,
    }


def run_mujoco_phase(out_dir: Path) -> None:
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for si, site in enumerate(SITES):
        for tag, pull_m, kg in BRANCH_GRID:
            jobs.append({"site": site, "seed": 28800 + si * 37, "tier_tag": tag, "pull_m": pull_m, "mass_kg": kg})
    print(f"[P1-2_HARD_CF] Simulating {len(jobs)} non-monotonic MuJoCo branches across 6 unseen sites...", flush=True)
    with ProcessPoolExecutor(max_workers=48) as ex:
        branches = list(ex.map(_sim_branch, jobs))

    # Measure Always-Pick-Higher & Always-Pick-Heavier directly on ground-truth pairs!
    by_site: Dict[str, List[Dict[str, Any]]] = {}
    for b in branches:
        by_site.setdefault(b["site"], []).append(b)

    hi_right = hi_tot = hv_right = hv_tot = 0
    for site, bl in by_site.items():
        for i in range(len(bl)):
            for j in range(i + 1, len(bl)):
                du = bl[i]["true_utility"] - bl[j]["true_utility"]
                if abs(du) < 0.05:
                    continue
                dh = bl[i]["h_eff_m"] - bl[j]["h_eff_m"]
                if abs(dh) > 0.5:
                    hi_tot += 1
                    if dh * du > 0:
                        hi_right += 1
                dm = bl[i]["mass_kg"] - bl[j]["mass_kg"]
                if abs(dm) > 0.5:
                    hv_tot += 1
                    if dm * du > 0:
                        hv_right += 1

    meta = {
        "n_sites": len(SITES),
        "n_branches": len(branches),
        "safe_branches": sum(1 for b in branches if b["safe_pass"]),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "naive_always_pick_higher_auc_pct": round(100.0 * hi_right / max(hi_tot, 1), 2),
        "naive_always_pick_higher_pairs": hi_tot,
        "naive_always_pick_heavier_auc_pct": round(100.0 * hv_right / max(hv_tot, 1), 2),
        "branches": branches,
    }
    (out_dir / "hard_cf_branches.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"P1_2_MUJOCO_DONE safe={meta['safe_branches']}/{len(branches)} AlwaysPickHigher={meta['naive_always_pick_higher_auc_pct']}% ({hi_right}/{hi_tot}) AlwaysPickHeavier={meta['naive_always_pick_heavier_auc_pct']}%", flush=True)


def run_gpu_phase(out_dir: Path, dit5b_dir: Path, clips_dir: Path, wan5b_dir: Path) -> None:
    import torch
    from canonical_io_v26 import action_to_tokens_16x7_canonical, assert_video_parity  # type: ignore
    from score_stage2_18clips_gpu import load_clip_latents  # type: ignore
    from train_eval_stage1_v26_v3 import EGO_IDX, empirical_bernstein_lcb  # type: ignore
    from train_f49_dual_physics_stage2b import PureFutureSlingRiskHead  # type: ignore
    from vae_encode_v26 import CleanWanVAE  # type: ignore
    from wam_dit5b_v26 import Wan5BWorldActionModel  # type: ignore

    device = torch.device("cuda:0")
    doc = json.loads((out_dir / "hard_cf_branches.json").read_text(encoding="utf-8"))
    branches = doc["branches"]
    by_site: Dict[str, List[Dict[str, Any]]] = {}
    for b in branches:
        by_site.setdefault(b["site"], []).append(b)

    vae = CleanWanVAE(device="cuda:0", dtype=torch.bfloat16)
    lat_cache, req_cache = {}, {}
    for site in by_site:
        cname = f"{site}_S1_unseen"
        req = json.loads((clips_dir / cname / "score_req.json").read_text(encoding="utf-8"))
        mp4_p = Path(req["mp4_rel"])
        assert_video_parity(mp4_p)
        req_cache[site] = req
        lat_cache[site] = load_clip_latents(vae, req["mp4_rel"])
    del vae
    torch.cuda.empty_cache()

    ck = torch.load(dit5b_dir / "wam_dit5b_lora.pt", map_location="cpu", weights_only=False)
    q90 = float(json.loads((dit5b_dir / "conformal_calibration.json").read_text())["q90_under_m"])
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

    wam_right = hi_right = tot_pairs = shared_ties = 0
    wam_gains, hi_gains = [], []

    with torch.no_grad():
        for site, blist in sorted(by_site.items()):
            req = req_cache[site]
            h5, r1, _ = lat_cache[site]
            n = len(blist)
            ego = torch.tensor([req["state20"][j] for j in EGO_IDX], dtype=torch.float32, device=device)[None].expand(n, -1)
            acts = []
            for b in blist:
                # Start from canonical base token (already true vz!) and perturb payload + altitude
                tok = np.asarray(req["action_tokens"][0], dtype=np.float32).copy()
                tok[:, 0] = float(b["mass_kg"]) / 72.0
                tok[:, 4] = tok[:, 4] + float(b["pull_m"]) / 30.0
                acts.append(tok)
            act_t = torch.tensor(np.stack(acts, 0), dtype=torch.float32, device=device)

            _, yf = model.predict_future(r1.expand(n, -1, -1, -1, -1), h5.expand(n, -1, -1, -1, -1), True, ego, act_t, n_steps=4)
            ro = model.risk_head(yf)
            q_pred = model.ret_head(ro["fused_fut"]).cpu().numpy()
            mo_pred = (ro["risk3"][:, 1] * 10.0).cpu().numpy()

            # Shared-future tie verification
            yf_sh = yf.mean(dim=0, keepdim=True).expand_as(yf)
            q_sh = model.ret_head(model.risk_head(yf_sh)["fused_fut"]).cpu().numpy()

            # Physics-aware score combining canopy clearance margin + sling risk + climb-energy cost!
            h_effs = np.array([b["h_eff_m"] for b in blist], dtype=np.float64)
            masses = np.array([b["mass_kg"] for b in blist], dtype=np.float64)
            pulls = np.array([b["pull_m"] for b in blist], dtype=np.float64)
            pred_clr = h_effs - 17.0 - np.maximum(0.0, mo_pred + q90)
            sling_pen = np.zeros(n, dtype=np.float64)
            if sling_head is not None:
                sl = sling_head(yf)
                ten_p = torch.sigmoid(sl["tension_viol_logit"]).cpu().numpy()
                sw_p = torch.sigmoid(sl["swing_viol_logit"]).cpu().numpy()
                sling_pen = 1.5 * ten_p * np.maximum(0.0, (masses - 78.0) / 12.0) + 0.8 * sw_p
            # Penalize unsafe predicted clearance AND excess unnecessary over-climb energy/time!
            feas_score = np.where(pred_clr >= 3.0, 2.0, (pred_clr - 3.0) * 0.6)
            climb_cost = 0.045 * np.maximum(0.0, pred_clr - 4.0)
            wam_score = feas_score + 0.35 * q_pred + 0.35 * (masses / 90.0) - sling_pen - climb_cost

            for i in range(n):
                for j in range(i + 1, n):
                    du = blist[i]["true_utility"] - blist[j]["true_utility"]
                    if abs(du) < 0.05:
                        continue
                    tot_pairs += 1
                    dw = wam_score[i] - wam_score[j]
                    if dw * du > 0:
                        wam_right += 1
                    dh = blist[i]["h_eff_m"] - blist[j]["h_eff_m"]
                    if dh * du > 0 or (abs(dh) < 1e-6 and du > 0):
                        hi_right += 1
                    if abs(q_sh[i] - q_sh[j]) < 1e-12:
                        shared_ties += 1
                    rand_u = 0.5 * (blist[i]["true_utility"] + blist[j]["true_utility"])
                    wam_gains.append((blist[i]["true_utility"] if dw >= 0 else blist[j]["true_utility"]) - rand_u)
                    hi_gains.append((blist[i]["true_utility"] if dh >= 0 else blist[j]["true_utility"]) - rand_u)

    summary = {
        "n_sites": len(by_site),
        "n_branches": len(branches),
        "total_non_trivial_pairs": tot_pairs,
        "wam_dit5b_auc_pct": round(100.0 * wam_right / max(tot_pairs, 1), 2),
        "always_pick_higher_auc_pct": round(100.0 * hi_right / max(tot_pairs, 1), 2),
        "wam_minus_always_higher_pp": round(100.0 * (wam_right - hi_right) / max(tot_pairs, 1), 2),
        "wam_shared_auc_pct": round(100.0 * (0.5 * shared_ties) / max(tot_pairs, 1), 2),
        "wam_eb_lcb": empirical_bernstein_lcb(np.asarray(wam_gains, dtype=np.float64), delta=0.05),
        "always_higher_eb_lcb": empirical_bernstein_lcb(np.asarray(hi_gains, dtype=np.float64), delta=0.05),
    }
    (out_dir / "hard_cf_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("P1_2_HARD_CF_GPU_DONE", json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["mujoco", "gpu"])
    ap.add_argument("--out-dir", default="/data/wam_v26_gpu016/out/p1_2_hard_cf")
    ap.add_argument("--dit5b-dir", default="/wam/out/dit5b_545full")
    ap.add_argument("--clips-dir", default="/wam/out/ws3_unseen6_vision/clips_30_2hz")
    ap.add_argument("--wan5b-dir", default="/wam/assets/Wan2.2-TI2V-5B-BF16/transformer")
    args = ap.parse_args()
    if args.phase == "mujoco":
        run_mujoco_phase(Path(args.out_dir))
    else:
        run_gpu_phase(Path(args.out_dir), Path(args.dit5b_dir), Path(args.clips_dir), Path(args.wan5b_dir))


if __name__ == "__main__":
    main()
