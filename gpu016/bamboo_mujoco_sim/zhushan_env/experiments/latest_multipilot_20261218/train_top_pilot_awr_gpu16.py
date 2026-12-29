"""GPU016 Top-Skill Pilot Filtered Offline RL (AWR-MLP on GPU 10) + 500 Hz MuJoCo Ablation.

Uses the freshly extracted 2026-12-18 39-pilot 10 Hz lifting dataset to:
  1. Build 10 Hz kinematic state-action datasets for 3 distinct pilot cohorts:
     - Top-Safe-Skill Cohort (S/A-grade pilots: ResidPPH > +24 RMB/h & Risk<15% < 25%)
     - All-Pilot Unfiltered Cohort (all 36 ranked pilots)
     - Low-Skill Cohort (D-grade bottom pilots)
  2. Train 3 PyTorch GPU Neural Policies (Advantage-Weighted Regression / AWR-MLP)
     on gpu016 BI-V150 GPU 10 (CUDA_VISIBLE_DEVICES=10).
  3. Export portable weights and run a 4-site 500 Hz MuJoCo 3D closed-loop ablation
     (1 held-out site per slope tier) proving that filtering out low-skill pilots
     and weighting by advantage yields higher profit & smoother control!
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

BASE_DIR = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/latest_multipilot_20261218")
OUT_DIR = BASE_DIR / "top_pilot_awr_rl"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_flight_transitions(args: Tuple[str, float, float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract 10Hz kinematic features X (N, 8), targets Y (N, 2) [vxy_next, vup_next], weights W (N,)."""
    check_path_str, adv_pph, cap_kg = args
    cp = Path(check_path_str)
    try:
        chk = json.loads(cp.read_text(encoding="utf-8"))
        csvgz = cp.parent / (chk["sha_playback"] + ".csv.gz")
        if not csvgz.exists():
            return np.empty((0, 8), np.float32), np.empty((0, 2), np.float32), np.empty((0,), np.float32)

        t_s, rel_h, vxy, vup, soc, load = [], [], [], [], [], []
        with gzip.open(csvgz, "rt", encoding="utf-8") as g:
            rdr = csv.DictReader(g)
            for row in rdr:
                t_s.append(float(row["t_s"]))
                rel_h.append(float(row["relative_height_m"]))
                vxy.append(float(row["vxy_ms"]))
                vup.append(float(row["vup_ms"]))
                sv = row.get("soc_raw", "")
                soc.append(float(sv) if sv not in ("", "None", None) else float("nan"))
                lv = row.get("load_proxy_kg", "")
                load.append(float(lv) if lv not in ("", "None", None) else 0.0)

        n = len(t_s)
        if n < 50:
            return np.empty((0, 8), np.float32), np.empty((0, 2), np.float32), np.empty((0,), np.float32)

        h = np.asarray(rel_h, dtype=np.float32)
        vx = np.asarray(vxy, dtype=np.float32)
        vz = np.asarray(vup, dtype=np.float32)
        s = np.asarray(soc, dtype=np.float32)
        # Forward-fill NaNs in soc
        valid_s = np.isfinite(s)
        if valid_s.any():
            idx = np.where(valid_s, np.arange(n), 0)
            np.maximum.accumulate(idx, out=idx)
            s = s[idx]
            s[~valid_s] = s[valid_s][0]
        else:
            s = np.full(n, 60.0, dtype=np.float32)
        ld = np.nan_to_num(np.asarray(load, dtype=np.float32), nan=0.0)
        is_ld = (ld >= 15.0).astype(np.float32)
        ld_ratio = np.clip(ld / max(cap_kg, 40.0), 0.0, 1.2)

        # Subsample every 2nd step (5 Hz) for fast diverse coverage, predicting 0.5s-ahead cruise target (5 steps)
        horizon = 5
        idx_t = np.arange(5, n - horizon, 2)
        if len(idx_t) < 20:
            return np.empty((0, 8), np.float32), np.empty((0, 2), np.float32), np.empty((0,), np.float32)

        # Filter airborne transit steps (rel_h > 3m and moving > 1.5 m/s)
        mask = (h[idx_t] > 3.0) & (vx[idx_t] > 1.5)
        idx_t = idx_t[mask]
        if len(idx_t) < 15:
            return np.empty((0, 8), np.float32), np.empty((0, 2), np.float32), np.empty((0,), np.float32)

        dvx_prev = (vx[idx_t] - vx[idx_t - 5]) / 0.5
        dvz_prev = (vz[idx_t] - vz[idx_t - 5]) / 0.5
        t_frac = (idx_t.astype(np.float32) / float(n))

        X = np.stack([
            vx[idx_t] / 15.0,
            vz[idx_t] / 6.0,
            np.clip(h[idx_t] / 150.0, -0.5, 2.0),
            is_ld[idx_t],
            ld_ratio[idx_t],
            s[idx_t] / 100.0,
            np.clip(dvx_prev / 5.0, -2.0, 2.0),
            np.clip(dvz_prev / 3.0, -2.0, 2.0),
        ], axis=-1).astype(np.float32)

        # Target: smooth 0.5s-ahead speed command (vxy, vup)
        Y = np.stack([
            vx[idx_t + horizon],
            vz[idx_t + horizon],
        ], axis=-1).astype(np.float32)

        # Advantage weight (AWR): higher sortie residual PPH gets higher weight
        w_val = float(math.exp(np.clip(adv_pph / 45.0, -2.5, 2.5)))
        W = np.full(len(idx_t), w_val, dtype=np.float32)
        return X, Y, W
    except Exception:
        return np.empty((0, 8), np.float32), np.empty((0, 2), np.float32), np.empty((0,), np.float32)


def build_datasets():
    t0 = time.time()
    ranking = json.loads((BASE_DIR / "pilot_skill_ranking_latest.json").read_text(encoding="utf-8"))
    valid = pd.read_parquet(BASE_DIR / "valid_full_bat_lift_sorties_latest.parquet")

    pilots = ranking["pilots"]
    top_safe_hashes = {
        p["pilot_hash"] for p in pilots
        if p["skill_residual_pph_yuan"] >= 24.0 and p["risk_lt15_pct"] < 25.0
    }
    low_skill_hashes = {
        p["pilot_hash"] for p in pilots
        if p["rank"] >= len(pilots) - 8
    }
    print(f"Top-Safe-Skill pilots ({len(top_safe_hashes)}): {sorted(top_safe_hashes)}", flush=True)
    print(f"Low-Skill pilots ({len(low_skill_hashes)}): {sorted(low_skill_hashes)}", flush=True)

    rng = np.random.default_rng(42)
    cohorts = {
        "top_safe_awr": valid[valid["pilot_hash"].isin(top_safe_hashes)],
        "all_pilots_bc": valid,
        "low_skill_bc": valid[valid["pilot_hash"].isin(low_skill_hashes)],
    }

    cohort_stats = {}
    for cname, sub in cohorts.items():
        # Sample up to 320 flights per cohort (balanced across pilots)
        if len(sub) > 320:
            sub = sub.sample(n=320, random_state=42)
        tasks = [
            (str(r["check_path"]), float(r["skill_residual_pph_yuan"]), float(r["cap_kg"]))
            for _, r in sub.iterrows()
        ]
        xs, ys, ws = [], [], []
        with ProcessPoolExecutor(max_workers=24) as pool:
            for X, Y, W in pool.map(extract_flight_transitions, tasks, chunksize=16):
                if len(X):
                    xs.append(X); ys.append(Y); ws.append(W)
        X_all = np.concatenate(xs, axis=0)
        Y_all = np.concatenate(ys, axis=0)
        W_all = np.concatenate(ws, axis=0)
        if cname != "top_safe_awr":
            W_all = np.ones_like(W_all)  # Standard unweighted BC for baselines
        np.savez_compressed(OUT_DIR / f"dataset_{cname}.npz", X=X_all, Y=Y_all, W=W_all)
        cohort_stats[cname] = {
            "n_flights": len(tasks),
            "n_transitions": int(len(X_all)),
            "mean_target_vxy_loaded": round(float(Y_all[X_all[:, 3] > 0.5, 0].mean()), 3),
            "mean_target_vxy_empty": round(float(Y_all[X_all[:, 3] < 0.5, 0].mean()), 3),
            "p90_target_vxy_loaded": round(float(np.percentile(Y_all[X_all[:, 3] > 0.5, 0], 90)), 3),
        }
        print(f"Built {cname}: {cohort_stats[cname]}", flush=True)

    (OUT_DIR / "cohort_dataset_stats.json").write_text(json.dumps(cohort_stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Dataset extraction done in {time.time()-t0:.1f}s", flush=True)


def train_gpu_models():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Training 3 Neural AWR/BC Policies on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    class KinematicPolicyMLP(nn.Module):
        def __init__(self, in_dim=8, out_dim=2, hidden=256):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Linear(hidden, 128),
                nn.SiLU(),
                nn.Linear(128, out_dim),
            )
        def forward(self, x):
            return self.net(x)

    train_reports = {}
    for cname in ["top_safe_awr", "all_pilots_bc", "low_skill_bc"]:
        t0 = time.time()
        d = np.load(OUT_DIR / f"dataset_{cname}.npz")
        X, Y, W = d["X"], d["Y"], d["W"]
        # 85/15 train/val split
        n = len(X)
        rng = np.random.default_rng(42)
        perm = rng.permutation(n)
        n_tr = int(0.85 * n)
        tr_idx, va_idx = perm[:n_tr], perm[n_tr:]

        X_tr = torch.from_numpy(X[tr_idx]).to(device)
        Y_tr = torch.from_numpy(Y[tr_idx]).to(device)
        W_tr = torch.from_numpy(W[tr_idx]).to(device)
        W_tr = W_tr / W_tr.mean()

        X_va = torch.from_numpy(X[va_idx]).to(device)
        Y_va = torch.from_numpy(Y[va_idx]).to(device)

        torch.manual_seed(42)
        model = KinematicPolicyMLP().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)

        bs = 2048
        best_val = 1e9
        best_sd = None
        for ep in range(1, 26):
            model.train()
            p = torch.randperm(n_tr, device=device)
            for s0 in range(0, n_tr, bs):
                mb = p[s0:s0 + bs]
                pred = model(X_tr[mb])
                per_sample = F.smooth_l1_loss(pred, Y_tr[mb], reduction="none").mean(dim=-1)
                loss = (per_sample * W_tr[mb]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                vp = model(X_va)
                v_mse = float(F.mse_loss(vp, Y_va).item())
                if v_mse < best_val:
                    best_val = v_mse
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_sd)
        model.eval()
        with torch.no_grad():
            vp = model(X_va).cpu().numpy()
            yv = Y[va_idx]
            mae_vxy = float(np.mean(np.abs(vp[:, 0] - yv[:, 0])))
            mae_vup = float(np.mean(np.abs(vp[:, 1] - yv[:, 1])))
            r2_vxy = float(1.0 - np.var(vp[:, 0] - yv[:, 0]) / max(np.var(yv[:, 0]), 1e-6))
            # Probe canonical mountain transit cruise speed prediction (loaded vs empty)
            probe_ld = torch.tensor([[10.0/15, 0.0, 40.0/150, 1.0, 0.85, 0.65, 0.0, 0.0]], device=device)
            probe_em = torch.tensor([[10.0/15, 0.0, 40.0/150, 0.0, 0.0,  0.65, 0.0, 0.0]], device=device)
            v_ld_pred = float(model(probe_ld)[0, 0].item())
            v_em_pred = float(model(probe_em)[0, 0].item())

        # Export pure-NumPy weights for .venv MuJoCo rollout
        np_w = {k.replace(".", "_"): v.detach().cpu().numpy() for k, v in model.state_dict().items()}
        np.savez(OUT_DIR / f"policy_{cname}.npz", **np_w)
        torch.save(model.state_dict(), OUT_DIR / f"policy_{cname}.pt")

        train_reports[cname] = {
            "n_train": n_tr,
            "n_val": n - n_tr,
            "val_mae_vxy_ms": round(mae_vxy, 4),
            "val_mae_vup_ms": round(mae_vup, 4),
            "val_r2_vxy": round(r2_vxy, 4),
            "probe_loaded_cruise_ms": round(v_ld_pred, 2),
            "probe_empty_cruise_ms": round(v_em_pred, 2),
            "wall_s": round(time.time() - t0, 2),
        }
        print(f"Trained {cname}: {train_reports[cname]}", flush=True)

    (OUT_DIR / "gpu_train_reports.json").write_text(json.dumps(train_reports, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _np_mlp_forward(w: Dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    def ln(h, g, b):
        mu = h.mean(axis=-1, keepdims=True)
        var = h.var(axis=-1, keepdims=True)
        return (h - mu) / np.sqrt(var + 1e-5) * g + b
    def silu(h):
        return h / (1.0 + np.exp(-np.clip(h, -20.0, 20.0)))
    h = x @ w["net_0_weight"].T + w["net_0_bias"]
    h = silu(ln(h, w["net_1_weight"], w["net_1_bias"]))
    h = h @ w["net_3_weight"].T + w["net_3_bias"]
    h = silu(ln(h, w["net_4_weight"], w["net_4_bias"]))
    h = silu(h @ w["net_6_weight"].T + w["net_6_bias"])
    return h @ w["net_8_weight"].T + w["net_8_bias"]


def _eval_one_mujoco_ablation(args: Tuple[str, str, List[float]]) -> Dict[str, Any]:
    scene_id, cname, payloads = args
    sys.path.insert(0, "/data/bamboo_mujoco_sim")
    from zhushan_env import env_gym
    from zhushan_env.spaces import ID_TO_PHASE

    weights = None if cname == "zero_residual_v5" else dict(np.load(OUT_DIR / f"policy_{cname}.npz"))
    env = env_gym.ZhushanSlingEnv(
        scene_id=scene_id, backend="mujoco", airframe="T100S",
        wind_ms=2.0, gust_amp_ms=0.5, max_laps=len(payloads), seed=42
    )
    obs, _ = env.reset(seed=42, options={
        "start_soc_pct": 98.0, "wind_ms": 2.0, "gust_amp_ms": 0.5, "payload_kg": float(payloads[0])
    })

    prev_vxy, prev_vz = 0.0, 0.0
    min_clr = 999.0
    max_sw = 0.0
    done = False
    steps = 0
    info = {}
    while not done and steps < 25000:
        uav_vel = obs[3:6]
        rel_tgt = obs[6:9]
        swing_deg = float(obs[12])
        clr = float(obs[14])
        soc = float(obs[15])
        is_ld = float(obs[17]) > 0.5
        phase = ID_TO_PHASE.get(int(round(float(obs[18]))), "ARMING")
        if clr < min_clr:
            min_clr = clr
        if is_ld and swing_deg > max_sw:
            max_sw = swing_deg

        vxy = float(math.hypot(uav_vel[0], uav_vel[1]))
        vz = float(uav_vel[2])
        act = np.zeros(4, dtype=np.float32)

        if weights is not None and phase in ("CRUISE_TO_B", "CLIMB_CRUISE_TO_A"):
            dist_xy = float(math.hypot(rel_tgt[0], rel_tgt[1]))
            if dist_xy > 12.0:
                x = np.array([[
                    vxy / 15.0, vz / 6.0, np.clip(float(obs[2]) / 150.0, -0.5, 2.0),
                    1.0 if is_ld else 0.0, 0.85 if is_ld else 0.0, soc / 100.0,
                    np.clip((vxy - prev_vxy) / 0.25, -2.0, 2.0),
                    np.clip((vz - prev_vz) / 0.15, -2.0, 2.0),
                ]], dtype=np.float32)
                pred = _np_mlp_forward(weights, x)[0]
                v_tgt = float(np.clip(pred[0], 4.5, 14.5))
                # Guide horizontal velocity residual toward pilot cohort's learned speed profile with swing taper
                taper = float(np.clip((18.0 - swing_deg) / 8.0, 0.0, 1.0)) if is_ld else 1.0
                dv_along = float(np.clip((v_tgt - vxy) * 0.45 * taper, -2.2, 2.2))
                ux, uy = float(rel_tgt[0]) / dist_xy, float(rel_tgt[1]) / dist_xy
                act[0] = float(np.clip((dv_along * ux) / 3.0, -0.75, 0.75))
                act[1] = float(np.clip((dv_along * uy) / 3.0, -0.75, 0.75))
                if is_ld:
                    act[3] = float(np.clip(0.15 + 0.45 * (swing_deg / 18.0), 0.0, 0.65))
        elif weights is not None and is_ld:
            act[3] = float(np.clip(0.15 + 0.45 * (swing_deg / 18.0), 0.0, 0.65))

        prev_vxy, prev_vz = vxy, vz
        obs, rew, term, trunc, info = env.step(act)
        steps += 1
        if term or trunc:
            done = True

    env.close()
    flight_s = float(info.get("total_flight_s", steps * 0.05))
    e_wh = float(info.get("total_energy_Wh", 0.0))
    tot_kg = float(info.get("total_payload_kg", sum(payloads)))
    end_soc = float(info.get("soc_pct", obs[15]))
    t_tot_s = flight_s + 90.0
    rev = 164.48169275842278 * (tot_kg / 1000.0)
    cost = 40.005397789686 * (t_tot_s / 3600.0) + 0.7936234346310782 * (e_wh / 1000.0) + 18.66
    pph = (rev - cost) / max(t_tot_s / 3600.0, 0.025)
    return {
        "scene_id": scene_id,
        "policy": cname,
        "n_laps": int(info.get("n_laps_completed", len(payloads))),
        "flight_s": round(flight_s, 2),
        "end_soc_pct": round(end_soc, 2),
        "max_swing_deg": round(max_sw, 2),
        "min_clearance_m": round(min_clr, 2),
        "safety_passed": bool(info.get("safety_passed", True)) and int(info.get("n_violations", 0)) == 0,
        "pph_yuan": round(pph, 2),
    }


def eval_mujoco_ablation():
    t0 = time.time()
    t1 = json.loads(Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/track1_20sites_multipilot/results_20sites_500hz.json").read_text(encoding="utf-8"))
    # Pick 4 diverse sites (1 per slope tier)
    want = ["A0058_S0019", "A0060_S0033", "A0048_S0015", "A0058_S0167"]
    smap = {s["site_id"]: [float(x[0]) for x in s["mujoco_rl_field3gear"]["schedule"]] for s in t1["per_site_verified_20sites"]}
    policies = ["zero_residual_v5", "low_skill_bc", "all_pilots_bc", "top_safe_awr"]
    tasks = [(sid, pol, smap[sid]) for sid in want for pol in policies]
    print(f"Running {len(tasks)} 500Hz MuJoCo closed-loop ablation sims across 4 slope tiers...", flush=True)
    with ProcessPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(_eval_one_mujoco_ablation, tasks))

    by_pol = {}
    for pol in policies:
        sub = [r for r in results if r["policy"] == pol]
        by_pol[pol] = {
            "mean_pph_yuan": round(float(np.mean([r["pph_yuan"] for r in sub])), 2),
            "mean_flight_s": round(float(np.mean([r["flight_s"] for r in sub])), 2),
            "mean_end_soc_pct": round(float(np.mean([r["end_soc_pct"] for r in sub])), 2),
            "mean_max_swing_deg": round(float(np.mean([r["max_swing_deg"] for r in sub])), 2),
            "safety_pass_count": sum(int(r["safety_passed"]) for r in sub),
            "n_sites": len(sub),
        }
    out = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": round(time.time() - t0, 1),
        "by_policy": by_pol,
        "per_site": results,
    }
    (OUT_DIR / "mujoco_500hz_cohort_ablation.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== GPU016 TOP-PILOT AWR-RL 500Hz MUJOCO ABLATION COMPLETE ===", flush=True)
    print(json.dumps(by_pol, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("extract", "all"):
        build_datasets()
    if mode in ("train", "all"):
        train_gpu_models()
    if mode in ("eval", "all"):
        eval_mujoco_ablation()
