#!/usr/bin/env python3
"""P1-1 Genuine Expert-Warm-Started Reinforcement Learning (pi_BC -> pi_RL+WAM) via PPO-GRPO.

STRICT ZERO-LEAKAGE / GENUINE 3-MODEL NEURAL ABLATION DESIGN:
  - ZERO calls to `env._effective_canopy_h` or any CHM/Oracle!
  - ZERO synthetic Gaussian noise around ground-truth canopy heights!
  - ZERO hand-crafted linear tension/swing formulas!
  - ZERO constant mean ego14/vis144 vectors!
  - Loads REAL `ego14`, REAL `vis144` (from 17f @ 2.0Hz Wan2.2 VAE), and REAL `wam4`
    computed via ACTUAL neural forward passes of `WAM-5B-DiT-545Full (+ PureFutureSlingRiskHead)`,
    `WAM-Latent10M`, and `M3-RGB1f` on strictly `full_545_v26` TRAIN windows (A0048_S0035 only,
    ZERO overlap with the 6 held-out unseen test mountains UNSEEN6).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

sys.path.insert(0, "/data/wam_v26_gpu016/zhushan_env_iso")
sys.path.insert(0, "/data/wam_v26_gpu016/src")

from action_space_v26_coarse import (  # type: ignore
    _compute_coarse_dem_seg_max,
    _smooth_zs_world,
)
from eval_stage2_3080ti_closedloop import (  # type: ignore
    compute_accounting,
    make_climb_energy_aware_policy,
)
from v26_env_bridge import make_zhushan_env_v26  # type: ignore
import zhushan_env.env_gym as eg  # type: ignore

EXPECTED_SHA = "b6c56f1a5ce5234acc29b5e7bbd7f758a477178759ea45deb8767d4e1c50e4ab"
RL_TRAIN_SITES = ["A0048_S0035"]
HELD_OUT_TEST_SITES = [
    "A0034_S0148",
    "A0048_S0015",
    "A0058_S0019",
    "A0061_S0057",
    "A0009_S0026",
    "A0055_S0021",
    "A0060_S0030",
]
assert set(RL_TRAIN_SITES).isdisjoint(set(HELD_OUT_TEST_SITES)), "LEAKAGE: RL train overlaps test!"


def run_torch_cpu(args_list: List[str]) -> None:
    cmd = [
        "docker", "run", "--rm",
        "--label", "owner=swapwam_v26_gpu016",
        "--pull=never", "--network", "none",
        "--cpus=8", "--memory=16g",
        "-e", "CUDA_VISIBLE_DEVICES=",
        "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-v", "/data/wam_v26_gpu016:/wam:rw",
        "-w", "/wam",
        "--entrypoint", "/usr/local/bin/python3.12",
        "corex:4.4.0",
        "/wam/src/ppo_update_step.py",
        *args_list,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def to_wam(p: Path) -> str:
    return str(p).replace("/data/wam_v26_gpu016", "/wam")


def build_continuous_waypoints_from_policy(
    env: Any, nom_d: float, h_cop30_m: float, lat_y_m: float
) -> Tuple[List[List[float]], float]:
    base = np.linspace(0.0, 1.0, 13)
    xs_nom = nom_d * (1.0 - base)
    ys_nom = float(np.clip(lat_y_m, -18.0, 18.0)) * (np.sin(np.pi * base) ** 2)
    h_val = float(np.clip(h_cop30_m, 20.0, 52.0))
    hs = np.full(13, h_val, dtype=float)
    dem_seg_max, _ = _compute_coarse_dem_seg_max(env, xs_nom, ys_nom, memory_bank=None)
    zw = _smooth_zs_world(dem_seg_max, hs)
    wps = [
        [round(float(nom_d * k / 12.0), 3), round(float(ys_nom[12 - k]), 3), round(float(zw[12 - k]), 2)]
        for k in range(1, 12)
    ]
    return wps, h_val


def _eval_episode_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    start_soc = float(job.get("start_soc_pct", 65.0))
    env = make_zhushan_env_v26(
        eg.ZhushanSlingEnv,
        site=job["site"],
        seed=int(job["seed"]),
        start_soc_pct=start_soc,
        wind_ms=float(job["wind_ms"]),
        wind_dir_deg=float(job["wind_dir_deg"]),
        gust_amp_ms=float(job["gust_amp_ms"]),
        regime=job["regime"],
        god_view_lookahead=False,
        anti_swing_mode="zv2_active",
        alt_limit_regime="empirical_t100s_2026_gen3",
        bundle_mass_sigma_kg=float(job["mass_sigma"]),
        pad_b_shift_xy_m=tuple(job["pad_b_shift_xy"]),
        pad_b_shift_z_m=float(job["pad_b_shift_z"]),
        gust_scale=float(job["gust_scale"]),
        require_v26=True,
        expected_sha256=EXPECTED_SHA,
    )
    env.reset(seed=int(job["seed"]))
    nom_d = float(getattr(env, "_nominal_d_m", env.d_m))

    h_cop30_m = float(np.clip(job["h_cop30_m"], 20.0, 52.0))
    vxy_mps = float(np.clip(job["vxy_mps"], 5.5, 11.8))
    lat_y_m = float(np.clip(job["lat_y_m"], -18.0, 18.0))
    load_kg = float(np.clip(job["load_kg"], 60.0, 92.0))

    wps, h_use = build_continuous_waypoints_from_policy(env, nom_d, h_cop30_m, lat_y_m)
    pol = make_climb_energy_aware_policy(
        env=env,
        payload_kg=load_kg,
        v_loaded=vxy_mps,
        h_use=h_use,
        wps=wps,
        vis_pull_m=max(0.0, h_use - 21.5),
        start_soc_pct=start_soc,
        min_safe_end_soc_pct=19.0,
    )
    raw = env.run_episode(pol, telemetry_hz=2.0, seed=int(job["seed"]))
    acc = compute_accounting(raw)

    net_h = float(acc["net_yuan_per_h_schemeA"])
    clr_m = float(acc["min_canopy_clr_m"])
    rew = net_h / 100.0 + 0.08 * min(clr_m, 4.0)
    if acc["true_phys_collision"]:
        rew -= 1.2
    elif acc["swing_violation"]:
        rew -= 0.7
    elif acc["margin_breach_3m"]:
        rew -= 0.4
    elif acc["low_soc_early_land"]:
        rew -= 0.4
    if acc["safe_pass"]:
        rew += 0.50
    return {"idx": job["idx"], "reward": round(float(rew), 5), **acc}


def load_real_neural_contexts(ctx_dir: Path, wm_tag: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    prov = json.loads((ctx_dir / "real_rl_train_contexts.json").read_text(encoding="utf-8"))
    assert prov["zero_oracle_canopy_reads"] is True, "AUDIT FAIL: oracle canopy read!"
    assert prov["zero_synthetic_noise"] is True, "AUDIT FAIL: synthetic noise!"
    assert prov["zero_overlap_with_unseen6"] is True, "AUDIT FAIL: site overlap!"
    assert int(prov["neural_forward_calls_train"][wm_tag]) >= 32, f"AUDIT FAIL: missing real calls for {wm_tag}!"

    arr = np.load(ctx_dir / "real_rl_train_contexts.npz")
    ego14 = arr["ego14"].astype(np.float32)
    vis144 = arr["vis144"].astype(np.float32)
    wam4 = arr[f"wam4_{wm_tag}"].astype(np.float32)

    scenarios = [
        ("nominal", 2.4, 0.6, 1.0, 3.5, (0.0, 0.0), 0.0),
        ("moderate_wind", 3.1, 0.85, 1.2, 4.5, (0.0, 0.0), 0.0),
        ("gusty_mass_var", 3.4, 1.05, 1.45, 6.0, (0.0, 0.0), 0.0),
        ("dynamic_drift", 2.9, 0.95, 1.6, 6.0, (14.0, 12.0), 14.0),
    ]
    ctxs: List[Dict[str, Any]] = []
    for i in range(len(ego14)):
        reg, w_ms, g_amp, g_sc, m_sig, pshift, pzsh = scenarios[i % len(scenarios)]
        ctxs.append({
            "site": "A0048_S0035",
            "scenario": reg,
            "seed_base": 33000 + i * 29,
            "wind_ms": w_ms,
            "gust_amp_ms": g_amp,
            "gust_scale": g_sc,
            "mass_sigma": m_sig,
            "pad_b_shift_xy": pshift,
            "pad_b_shift_z": pzsh,
            "regime": "dynamic_drift" if reg == "dynamic_drift" else "seen_site",
            "ego14": ego14[i],
            "vis144": vis144[i],
            "wam4": wam4[i],
        })
    return ctxs, prov


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bc-ckpt", default="/data/wam_v26_gpu016/out/true_expert_bc_p0/pi_bc_expert.pt")
    ap.add_argument("--real-ctx-dir", default="/data/wam_v26_gpu016/out/p1_rl_real_contexts")
    ap.add_argument("--out-dir", default="/data/wam_v26_gpu016/out/p1_rl_wam_dit5b")
    ap.add_argument("--wm-tag", required=True, choices=["WAM_5B_DiT", "WAM_10M", "RGB1f"])
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--rollouts-per-iter", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--kl-bc-coef", type=float, default=0.025)
    ap.add_argument("--train-start-soc", type=float, default=65.0)
    ap.add_argument("--workers", type=int, default=36)
    ap.add_argument("--seed", type=int, default=2691)
    args = ap.parse_args()

    t0 = time.monotonic()
    ctxs, prov = load_real_neural_contexts(Path(args.real_ctx_dir), args.wm_tag)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cur_ckpt = out_dir / "pi_rl_cur.pt"
    best_ckpt = out_dir / "pi_rl_wam.pt"
    batch_in = out_dir / "_batch_in.npz"
    batch_out = out_dir / "_batch_out.npz"
    stats_js = out_dir / "_step_stats.json"

    run_torch_cpu(["init", "--bc-ckpt", to_wam(Path(args.bc_ckpt)), "--cur-ckpt", to_wam(cur_ckpt), "--lr", str(args.lr)])
    shutil.copyfile(cur_ckpt, best_ckpt)

    print(
        f"[P1_RL_REAL {args.wm_tag}] Warm-started from pi_BC; {len(ctxs)} REAL neural-forward windows "
        f"(zero_oracle=True, calls={prov['neural_forward_calls_train'][args.wm_tag]}), "
        f"{args.iters} PPO-GRPO iters x {args.rollouts_per_iter} eps",
        flush=True,
    )

    learning_curve: List[Dict[str, Any]] = []
    best_score = -1e9

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for it in range(0, args.iters + 1):
            is_eval0 = (it == 0)
            chosen_ctxs = [ctxs[(it * args.rollouts_per_iter + k) % len(ctxs)] for k in range(args.rollouts_per_iter)]
            ego_b = np.stack([c["ego14"] for c in chosen_ctxs], 0)
            vis_b = np.stack([c["vis144"] for c in chosen_ctxs], 0)
            wam_b = np.stack([c["wam4"] for c in chosen_ctxs], 0)
            np.savez(batch_in, ego=ego_b, vis=vis_b, wam=wam_b)

            sample_args = [
                "sample", "--cur-ckpt", to_wam(cur_ckpt),
                "--batch-npz", to_wam(batch_in), "--out-npz", to_wam(batch_out),
                "--seed", str(args.seed + it * 131),
            ]
            if is_eval0:
                sample_args.append("--deterministic")
            run_torch_cpu(sample_args)
            sd = np.load(batch_out)
            act_phys = sd["act_phys"]

            jobs = [
                {
                    "idx": k,
                    "site": c["site"],
                    "seed": int(c["seed_base"] + it * 7 + k),
                    "wind_ms": c["wind_ms"],
                    "wind_dir_deg": float((45 + 70 * k) % 360),
                    "gust_amp_ms": c["gust_amp_ms"],
                    "gust_scale": c["gust_scale"],
                    "mass_sigma": c["mass_sigma"],
                    "pad_b_shift_xy": c["pad_b_shift_xy"],
                    "pad_b_shift_z": c["pad_b_shift_z"],
                    "regime": c["regime"],
                    "start_soc_pct": float(args.train_start_soc),
                    "h_cop30_m": float(act_phys[k, 0]),
                    "vxy_mps": float(act_phys[k, 1]),
                    "lat_y_m": float(act_phys[k, 3]),
                    "load_kg": float(act_phys[k, 4]),
                }
                for k, c in enumerate(chosen_ctxs)
            ]

            eps = sorted(list(ex.map(_eval_episode_worker, jobs)), key=lambda r: r["idx"])
            rews = np.array([r["reward"] for r in eps], dtype=np.float32)

            sp_pct = round(100.0 * sum(1 for r in eps if r["safe_pass"]) / len(eps), 1)
            tpc_pct = round(100.0 * sum(1 for r in eps if r["true_phys_collision"]) / len(eps), 1)
            swv_pct = round(100.0 * sum(1 for r in eps if r["swing_violation"]) / len(eps), 1)
            mean_net = round(float(np.mean([r["net_yuan_per_h_schemeA"] for r in eps])), 2)
            mean_clr = round(float(np.mean([r["min_canopy_clr_m"] for r in eps])), 2)
            mean_h = round(float(np.mean([j["h_cop30_m"] for j in jobs])), 2)
            mean_kg = round(float(np.mean([j["load_kg"] for j in jobs])), 2)

            st_upd = {"grad_l2_norm": 0.0, "kl_to_bc": 0.0, "weight_delta_from_bc_l2": 0.0}
            if not is_eval0:
                np.savez(
                    batch_in, ego=ego_b, vis=vis_b, wam=wam_b,
                    act_norm=sd["act_norm"], old_logp=sd["old_logp"], old_val=sd["old_val"], rews=rews,
                )
                run_torch_cpu([
                    "update", "--cur-ckpt", to_wam(cur_ckpt), "--batch-npz", to_wam(batch_in),
                    "--stats-json", to_wam(stats_js), "--lr", str(args.lr), "--kl-bc-coef", str(args.kl_bc_coef),
                ])
                st_upd = json.loads(stats_js.read_text(encoding="utf-8"))

            rec = {
                "iter": it,
                "label": "Iter0_pi_BC_WarmStart" if it == 0 else f"Iter{it}_PPO",
                "n_episodes": len(eps),
                "mean_reward": round(float(np.mean(rews)), 4),
                "safe_pass_pct": sp_pct,
                "true_phys_collision_pct": tpc_pct,
                "swing_violation_pct": swv_pct,
                "mean_net_yuan_per_h": mean_net,
                "mean_min_clr_m": mean_clr,
                "mean_cmd_h_cop30_m": mean_h,
                "mean_cmd_load_kg": mean_kg,
                **st_upd,
                "elapsed_s": round(time.monotonic() - t0, 1),
            }
            learning_curve.append(rec)
            print(
                f"[PPO_REAL {args.wm_tag} it={it:2d}/{args.iters}] rew={rec['mean_reward']:+.3f} sp={sp_pct:5.1f}% "
                f"tpc={tpc_pct:5.1f}% net={mean_net:+7.2f} clr={mean_clr:5.2f}m h={mean_h:4.1f}m kg={mean_kg:4.1f} "
                f"dW={st_upd['weight_delta_from_bc_l2']:.3f} dt={rec['elapsed_s']:.0f}s",
                flush=True,
            )

            if it >= 1 and float(np.mean(rews)) > best_score:
                best_score = float(np.mean(rews))
                shutil.copyfile(cur_ckpt, best_ckpt)

        # Final deterministic evaluation on exact Iter-0 scenarios (apples-to-apples!)
        chosen_f = [ctxs[k % len(ctxs)] for k in range(args.rollouts_per_iter)]
        ego_f = np.stack([c["ego14"] for c in chosen_f], 0)
        vis_f = np.stack([c["vis144"] for c in chosen_f], 0)
        wam_f = np.stack([c["wam4"] for c in chosen_f], 0)
        np.savez(batch_in, ego=ego_f, vis=vis_f, wam=wam_f)
        run_torch_cpu([
            "sample", "--cur-ckpt", to_wam(best_ckpt), "--batch-npz", to_wam(batch_in),
            "--out-npz", to_wam(batch_out), "--seed", str(args.seed + 9999), "--deterministic",
        ])
        ap_f = np.load(batch_out)["act_phys"]
        jobs_f = [
            {
                "idx": k, "site": c["site"], "seed": int(c["seed_base"] + k),
                "wind_ms": c["wind_ms"], "wind_dir_deg": float((45 + 70 * k) % 360),
                "gust_amp_ms": c["gust_amp_ms"], "gust_scale": c["gust_scale"],
                "mass_sigma": c["mass_sigma"], "pad_b_shift_xy": c["pad_b_shift_xy"],
                "pad_b_shift_z": c["pad_b_shift_z"], "regime": c["regime"],
                "start_soc_pct": float(args.train_start_soc),
                "h_cop30_m": float(ap_f[k, 0]), "vxy_mps": float(ap_f[k, 1]),
                "lat_y_m": float(ap_f[k, 3]), "load_kg": float(ap_f[k, 4]),
            }
            for k, c in enumerate(chosen_f)
        ]
        eps_f = sorted(list(ex.map(_eval_episode_worker, jobs_f)), key=lambda r: r["idx"])
        rec_f = {
            "iter": args.iters + 1,
            "label": "Final_RL_Best_Deterministic",
            "n_episodes": len(eps_f),
            "mean_reward": round(float(np.mean([r["reward"] for r in eps_f])), 4),
            "safe_pass_pct": round(100.0 * sum(1 for r in eps_f if r["safe_pass"]) / len(eps_f), 1),
            "true_phys_collision_pct": round(100.0 * sum(1 for r in eps_f if r["true_phys_collision"]) / len(eps_f), 1),
            "swing_violation_pct": round(100.0 * sum(1 for r in eps_f if r["swing_violation"]) / len(eps_f), 1),
            "mean_net_yuan_per_h": round(float(np.mean([r["net_yuan_per_h_schemeA"] for r in eps_f])), 2),
            "mean_min_clr_m": round(float(np.mean([r["min_canopy_clr_m"] for r in eps_f])), 2),
            "mean_cmd_h_cop30_m": round(float(np.mean([j["h_cop30_m"] for j in jobs_f])), 2),
            "mean_cmd_load_kg": round(float(np.mean([j["load_kg"] for j in jobs_f])), 2),
            "grad_l2_norm": learning_curve[-1]["grad_l2_norm"],
            "kl_to_bc": learning_curve[-1]["kl_to_bc"],
            "weight_delta_from_bc_l2": learning_curve[-1]["weight_delta_from_bc_l2"],
            "elapsed_s": round(time.monotonic() - t0, 1),
        }
        learning_curve.append(rec_f)
        print(
            f"[PPO_REAL {args.wm_tag} FINAL_DET] rew={rec_f['mean_reward']:+.3f} sp={rec_f['safe_pass_pct']:5.1f}% "
            f"tpc={rec_f['true_phys_collision_pct']:5.1f}% net={rec_f['mean_net_yuan_per_h']:+7.2f} "
            f"clr={rec_f['mean_min_clr_m']:5.2f}m h={rec_f['mean_cmd_h_cop30_m']:4.1f}m kg={rec_f['mean_cmd_load_kg']:4.1f}",
            flush=True,
        )

    for tmp in (batch_in, batch_out, stats_js):
        tmp.unlink(missing_ok=True)
    assert learning_curve[-1]["weight_delta_from_bc_l2"] > 0.01, "AUDIT FAIL: RL weights did not move!"

    summary = {
        "wm_tag": args.wm_tag,
        "train_sites": RL_TRAIN_SITES,
        "held_out_test_sites": HELD_OUT_TEST_SITES,
        "zero_site_overlap": True,
        "zero_oracle_canopy_reads": True,
        "zero_synthetic_noise": True,
        "real_neural_forward_calls_train": int(prov["neural_forward_calls_train"][args.wm_tag]),
        "iter0_bc": learning_curve[0],
        "final_rl": learning_curve[-1],
        "delta_net_bc_to_final": round(learning_curve[-1]["mean_net_yuan_per_h"] - learning_curve[0]["mean_net_yuan_per_h"], 2),
        "delta_sp_bc_to_final_pp": round(learning_curve[-1]["safe_pass_pct"] - learning_curve[0]["safe_pass_pct"], 1),
        "learning_curve": learning_curve,
    }
    (out_dir / "rl_learning_curve.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"P1_RL_REAL_DONE {args.wm_tag} Iter0_BC({learning_curve[0]['safe_pass_pct']}%, {learning_curve[0]['mean_net_yuan_per_h']:+.2f}) "
        f"-> Final_RL({learning_curve[-1]['safe_pass_pct']}%, {learning_curve[-1]['mean_net_yuan_per_h']:+.2f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
