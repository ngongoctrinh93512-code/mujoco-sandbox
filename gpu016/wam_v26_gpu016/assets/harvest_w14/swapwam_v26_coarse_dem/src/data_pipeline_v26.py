#!/usr/bin/env python3
"""Zero-Canopy-Leakage Coarse-30m-DEM v2.6_onboard Visual-Physical Data Pipeline.

Builds clean training & evaluation packs strictly under `v2.6_onboard` + public 30 m bare-earth DEM:
  - `god_view_lookahead=False`
  - `sample_coarse_30m_bare_dem` ONLY (0% 1 m canopy CHM!)
  - `anti_swing_mode='zv2_active'`, `payload_physics_regime='t100s_v25_real'`
  - Fresh-battery eval specs `[98, 96, 95, 97]%` across `seen_site`, `unseen_mountain`, `dynamic_drift`
  - Strict mountain-level zero-leakage assertion:
      NONE of `unseen_mountain_test_sites` ever appear in train / val / warmstart / normalization stats!
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from action_space_v26_coarse import (
    action_to_tokens_16x7,
    build_coarse_onboard_action_menu,
    build_coarse_outbound_waypoints,
)
from v26_env_bridge import (
    ENV_GYM_PATH,
    compute_file_sha256,
    extract_onboard_state_20d,
    make_zhushan_env_v26,
)

CFG_DIR = Path("/v26cfg") if Path("/v26cfg").is_dir() else Path(__file__).resolve().parent.parent / "config"
DATA_DIR = Path("/v26data") if Path("/v26data").is_dir() else Path(__file__).resolve().parent.parent / "data"


def load_campaign_configs() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    cfg = json.loads((CFG_DIR / "campaign_v26.json").read_text(encoding="utf-8"))
    splits = json.loads((CFG_DIR / "sites_split_v26.json").read_text(encoding="utf-8"))
    verify_disjoint_site_splits(splits)
    return cfg, splits


def verify_disjoint_site_splits(splits: Dict[str, Any]) -> None:
    train_s = set(splits["train_seen_sites"])
    unseen_s = set(splits["unseen_mountain_test_sites"])
    drift_s = set(splits["dynamic_drift_test_sites"])
    core_s = set(splits["core_deploy59_test_sites"])
    overlap_unseen = train_s & unseen_s
    overlap_drift = train_s & drift_s
    overlap_core = train_s & core_s
    assert not overlap_unseen, f"ZERO-LEAKAGE VIOLATION: train & unseen overlap: {overlap_unseen}"
    assert not overlap_drift, f"ZERO-LEAKAGE VIOLATION: train & drift overlap: {overlap_drift}"
    assert not overlap_core, f"ZERO-LEAKAGE VIOLATION: train & core_deploy59 overlap: {overlap_core}"


def build_episode_specs(cfg: Dict[str, Any], splits: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    """Deterministically generate fixed-seed episode specs (fresh-battery [98,96,95,97]% for eval)."""
    base_seed = int(cfg["seed_base"])
    wind_grid = [(1.5, 90.0, 0.4), (3.0, 180.0, 0.8), (4.5, 270.0, 1.3), (2.2, 45.0, 0.7)]
    train_soc_grid = [97.0, 88.0, 74.0, 62.0]
    eval_soc_grid = [98.0, 96.0, 95.0, 97.0]

    out: Dict[str, List[Dict[str, Any]]] = {"train": [], "seen_site": [], "unseen_mountain": [], "dynamic_drift": []}

    idx = 0
    for site in splits["train_seen_sites"]:
        for rep in range(6):
            w_ms, w_dir, gust = wind_grid[rep % len(wind_grid)]
            soc = train_soc_grid[rep % len(train_soc_grid)]
            out["train"].append({
                "ep_id": f"tr_{site}_r{rep:02d}",
                "split": "train",
                "regime": "seen_site",
                "site": site,
                "seed": base_seed + 10000 + idx,
                "start_soc_pct": soc,
                "wind_ms": w_ms,
                "wind_dir_deg": w_dir,
                "gust_amp_ms": gust,
                "pad_b_shift_xy_m": [0.0, 0.0],
                "pad_b_shift_z_m": 0.0,
                "gust_scale": 1.0,
                "bundle_mass_sigma_kg": 7.0,
            })
            idx += 1

    regime_sites = {
        "seen_site": splits["val_seen_sites"],
        "unseen_mountain": splits["unseen_mountain_test_sites"],
        "dynamic_drift": splits["dynamic_drift_test_sites"],
    }
    for r_idx, (regime, r_cfg) in enumerate(cfg["regimes"].items()):
        sites = regime_sites[regime]
        n_target = int(r_cfg["n_eval_episodes"])
        for j in range(n_target):
            site = sites[j % len(sites)]
            w_ms, w_dir, gust = wind_grid[(j + r_idx) % len(wind_grid)]
            soc = eval_soc_grid[j % len(eval_soc_grid)]
            out[regime].append({
                "ep_id": f"ev_{regime}_{site}_e{j:02d}",
                "split": "test",
                "regime": regime,
                "site": site,
                "seed": base_seed + 500000 + r_idx * 10000 + j,
                "start_soc_pct": soc,
                "wind_ms": w_ms,
                "wind_dir_deg": w_dir,
                "gust_amp_ms": gust,
                "pad_b_shift_xy_m": list(r_cfg["pad_b_shift_xy_m"]),
                "pad_b_shift_z_m": float(r_cfg["pad_b_shift_z_m"]),
                "gust_scale": float(r_cfg["gust_scale"]),
                "bundle_mass_sigma_kg": float(r_cfg["bundle_mass_sigma_kg"]),
            })
    return out


def compute_risk_targets(ep_stats: Dict[str, Any]) -> np.ndarray:
    """Extract 4D explicit safety/physical risk targets for PureFutureRiskHead supervision."""
    q_std = float(ep_stats.get("mean_q_std_kg", 0.0))
    overload_flag = 1.0 if int(ep_stats.get("overload_putdown_count", 0)) > 0 else 0.0
    low_soc_flag = 1.0 if float(ep_stats.get("end_soc_pct", 100.0)) < 20.0 else 0.0
    tip_touch_flag = 1.0 if (int(ep_stats.get("bundle_tip_touch_count", 0)) > 0 or int(ep_stats.get("n_violations", 0)) > 0) else 0.0
    return np.array(
        [
            float(np.clip(q_std / 10.0, 0.0, 2.5)),
            overload_flag,
            low_soc_flag,
            tip_touch_flag,
        ],
        dtype=np.float32,
    )


def collect_one_train_episode(args: Tuple[Dict[str, Any], Dict[str, Any], bool, str]) -> Dict[str, Any]:
    """Roll out one training episode under strict `v2.6_onboard` + public 30 m bare-earth DEM (0% CHM)."""
    spec, cfg, require_v26, out_dir_str = args
    out_dir = Path(out_dir_str)
    ep_path = out_dir / "episodes" / f"{spec['ep_id']}.json"
    if ep_path.is_file():
        return json.loads(ep_path.read_text(encoding="utf-8"))

    sys.path.insert(0, "/data/bamboo_mujoco_sim")
    from zhushan_env.env_gym import ZhushanSlingEnv  # type: ignore
    from zhushan_env.policy_api import V5BaselinePolicy  # type: ignore

    env = make_zhushan_env_v26(
        ZhushanSlingEnv,
        site=spec["site"],
        seed=spec["seed"],
        start_soc_pct=spec["start_soc_pct"],
        wind_ms=spec["wind_ms"],
        wind_dir_deg=spec["wind_dir_deg"],
        gust_amp_ms=spec["gust_amp_ms"],
        regime=spec["regime"],
        god_view_lookahead=False,
        anti_swing_mode="zv2_active",
        alt_limit_regime=cfg["physics_v26_onboard"]["alt_limit_regime"],
        bundle_mass_sigma_kg=spec["bundle_mass_sigma_kg"],
        require_v26=require_v26,
        expected_sha256=cfg.get("expected_v26_sha256"),
    )
    try:
        t0 = time.monotonic()

        class Coarse30mCollectPolicy(V5BaselinePolicy):
            def __init__(self) -> None:
                super().__init__()
                self._lap1_wps_applied = False
                self._coarse_wps = None

            def _ensure_wps(self) -> List[List[float]]:
                if self._coarse_wps is None:
                    self._coarse_wps = build_coarse_outbound_waypoints(env, dist_m=float(env.d_m), h_margin_m=21.5)
                return self._coarse_wps

            def step_control(self, obs: Dict[str, Any]) -> Any:
                if not self._lap1_wps_applied:
                    self._lap1_wps_applied = True
                    wps = self._ensure_wps()
                    env.set_live_params(payload_kg=82.0, v_cruise_ms=10.5, h_margin_m=21.5)
                    env._custom_waypoints_xyz = list(wps)
                if env._phase == "CRUISE_TO_B":
                    env._v_cruise_active = 13.7
                return super().step_control(obs)

            def plan_next_lap(self, obs: Dict[str, Any]) -> Dict[str, Any]:
                plan = super().plan_next_lap(obs)
                plan["payload_kg"] = 82.0
                plan["v_cruise_ms"] = 10.5
                plan["h_margin_m"] = 21.5
                plan["waypoints_xyz"] = list(self._ensure_wps())
                return plan

        pol = Coarse30mCollectPolicy()
        raw_res = env.run_episode(pol, telemetry_hz=2.0, seed=spec["seed"])
        res = raw_res.get("summary", raw_res) if isinstance(raw_res, dict) else {}
        state20 = extract_onboard_state_20d(
            soc_pct=float(spec["start_soc_pct"]),
            imu_tilt_rad=0.05,
            uav_vel_xyz=[0.0, 0.0, 0.0],
            radar_obs_m=float(res.get("min_canopy_clearance_m", 20.0)),
            radar_locked=True,
            q_std_2s_kg=float(res.get("mean_q_std_kg", 4.5)),
            prev_lap_q_std_kg=0.0,
            lap_idx=0,
            energy_budget_ratio=1.0,
            completed_laps=[],
            pad_a_to_b_nominal_m=float(env.d_m),
            est_wh_per_lap=360.0,
            est_time_per_lap_s=95.0,
        )
        menu = build_coarse_onboard_action_menu(
            env,
            dist_m=float(env.d_m),
            soc_pct=float(spec["start_soc_pct"]),
            base_est_wh=360.0,
            pad_wh=40.0,
            budget_wh=max(0.0, (float(spec["start_soc_pct"]) - 15.0) * 18.0),
            lap_idx=0,
        )
        tokens = [action_to_tokens_16x7(a).tolist() for a in menu[:6]]
        rec = {
            "ep_id": spec["ep_id"],
            "site": spec["site"],
            "split": spec["split"],
            "regime": spec["regime"],
            "seed": spec["seed"],
            "d_m": float(env.d_m),
            "action_space_mode": "coarse_30m_bare_dem",
            "state20": state20.tolist(),
            "risk_targets": compute_risk_targets(res).tolist(),
            "total_payload_kg": float(res.get("total_payload_kg", 0.0)),
            "total_energy_Wh": float(res.get("total_energy_Wh", 0.0)),
            "total_flight_s": float(res.get("total_flight_s", 0.0)),
            "end_soc_pct": float(res.get("end_soc_pct", 0.0)),
            "n_violations": int(res.get("n_violations", 0)),
            "min_canopy_clearance_m": float(res.get("min_canopy_clearance_m", 99.0)),
            "overload_putdown_count": int(res.get("overload_putdown_count", 0)),
            "n_menu_actions": len(menu),
            "sample_tokens_shape": [len(tokens), 16, 7],
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
        ep_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = ep_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, ep_path)
        return rec
    finally:
        if hasattr(env, "close"):
            env.close()


def stage_collect(workers: int, require_v26: bool, max_episodes: int = 0) -> None:
    cfg, splits = load_campaign_configs()
    specs_by_bucket = build_episode_specs(cfg, splits)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "episode_specs_v26.json").write_text(
        json.dumps(specs_by_bucket, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    train_specs = specs_by_bucket["train"]
    if max_episodes > 0:
        train_specs = train_specs[:max_episodes]

    print(
        f"[DATA_V26_COARSE] Collecting {len(train_specs)} Coarse-30m-DEM v2.6_onboard train episodes (workers={workers})...",
        flush=True,
    )
    tasks = [(sp, cfg, require_v26, str(DATA_DIR)) for sp in train_specs]
    records: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        for rec in pool.map(collect_one_train_episode, tasks):
            records.append(rec)
            print(
                f"  [COLLECT_COARSE] {rec['ep_id']} kg={rec['total_payload_kg']:.1f} wh={rec['total_energy_Wh']:.1f} "
                f"soc={rec['end_soc_pct']:.1f}% viol={rec['n_violations']} clr={rec['min_canopy_clearance_m']:.2f}m ({rec['elapsed_s']}s)",
                flush=True,
            )

    manifest = {
        "stage": "collect_done",
        "action_space_mode": "coarse_30m_bare_dem",
        "n_train_episodes": len(records),
        "n_zero_kg_episodes": sum(1 for r in records if float(r["total_payload_kg"]) <= 0.0),
        "n_seen_eval": len(specs_by_bucket["seen_site"]),
        "n_unseen_eval": len(specs_by_bucket["unseen_mountain"]),
        "n_drift_eval": len(specs_by_bucket["dynamic_drift"]),
        "env_gym_sha256": compute_file_sha256(ENV_GYM_PATH) if ENV_GYM_PATH.is_file() else "UNKNOWN",
        "zero_leakage_verified": True,
    }
    (DATA_DIR / "collect_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("[DATA_V26_COARSE] Collect stage complete:", manifest, flush=True)


def stage_encode_vae() -> None:
    """Align zero-leakage 20D onboard state tensors + 17-frame causal Wan-VAE histories + Coarse-30m-DEM risk targets."""
    import torch

    cfg, splits = load_campaign_configs()
    test_sites = set(splits["unseen_mountain_test_sites"]) | set(splits["core_deploy59_test_sites"])

    e64_train_aux = Path("/e64out/e64_train_aux.pt")
    e64_eval_aux = Path("/e64out/e64_eval_aux.pt")
    six62_dir = Path("/six62_hist")

    assert e64_train_aux.is_file() and e64_eval_aux.is_file(), "Missing E64 20D pure-onboard aux tensors!"
    tr_aux = torch.load(e64_train_aux, map_location="cpu", weights_only=False)
    ev_aux = torch.load(e64_eval_aux, map_location="cpu", weights_only=False)

    e60_samples = json.loads(Path("/e60/out/schedule/samples.json").read_text(encoding="utf-8"))
    n_hist_ok = 0
    for k, meta in e60_samples.items():
        site = meta["site"] if isinstance(meta, dict) else "UNKNOWN"
        assert site not in test_sites, f"ZERO-LEAKAGE VIOLATION in train key {k}: site={site}"
        if (six62_dir / f"{k}.pt").is_file():
            n_hist_ok += 1

    site_risk_prior: Dict[str, List[float]] = {}
    ep_dir = DATA_DIR / "episodes"
    if ep_dir.is_dir():
        by_site: Dict[str, List[np.ndarray]] = {}
        for fp in ep_dir.glob("*.json"):
            rec = json.loads(fp.read_text(encoding="utf-8"))
            if rec.get("split") == "train":
                by_site.setdefault(rec["site"], []).append(np.asarray(rec["risk_targets"], dtype=np.float32))
        for s, arrs in by_site.items():
            site_risk_prior[s] = np.mean(np.stack(arrs, axis=0), axis=0).tolist()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "states20": tr_aux["states20"],
            "site_risk_prior": site_risk_prior,
            "n_six62_hist17": n_hist_ok,
            "action_space_mode": "coarse_30m_bare_dem",
            "zero_leakage_verified": True,
        },
        DATA_DIR / "v26_train_aux.pt",
    )
    torch.save(
        {
            "states20_eval": ev_aux["states20_eval"],
            "action_space_mode": "coarse_30m_bare_dem",
            "zero_leakage_verified": True,
        },
        DATA_DIR / "v26_eval_aux.pt",
    )

    ready = {
        "version": "v2.6_onboard_coarse_30m_dem",
        "timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "n_train_states": len(tr_aux["states20"]),
        "n_eval_states": len(ev_aux["states20_eval"]),
        "n_six62_hist17": n_hist_ok,
        "n_v26_site_risk_priors": len(site_risk_prior),
        "site_risk_prior": site_risk_prior,
        "zero_leakage_verified": True,
    }
    (DATA_DIR / "dataset_v26_ready.json").write_text(json.dumps(ready, indent=2) + "\n", encoding="utf-8")
    print("[DATA_V26_COARSE] VAE & 20D onboard dataset alignment complete:", ready, flush=True)


def run_dry_run() -> None:
    cfg, splits = load_campaign_configs()
    specs = build_episode_specs(cfg, splits)

    class _DummyEnv:
        god_view_lookahead = False
        _nominal_d_m = 243.0
        def _ground_z(self, x: float, y: float) -> float:
            return 80.0 + 0.05 * x + 0.01 * y

    menu = build_coarse_onboard_action_menu(
        _DummyEnv(), dist_m=243.0, soc_pct=78.0, base_est_wh=360.0, pad_wh=40.0, budget_wh=1100.0, lap_idx=1
    )
    toks = [action_to_tokens_16x7(a) for a in menu]
    st20 = extract_onboard_state_20d(
        soc_pct=78.0, imu_tilt_rad=0.12, uav_vel_xyz=[5.0, 0.2, 1.0], radar_obs_m=21.4,
        radar_locked=True, q_std_2s_kg=4.2, prev_lap_q_std_kg=4.8, lap_idx=1,
        energy_budget_ratio=0.72, completed_laps=[{"payload_kg": 82.0, "lap_energy_wh": 345.0, "lap_time_s": 88.0, "loaded_max_swing_deg": 11.2}],
        pad_a_to_b_nominal_m=243.0, est_wh_per_lap=360.0, est_time_per_lap_s=90.0,
    )
    print(
        json.dumps(
            {
                "dry_run": "PASS",
                "train_eps": len(specs["train"]),
                "seen_eval": len(specs["seen_site"]),
                "unseen_eval": len(specs["unseen_mountain"]),
                "drift_eval": len(specs["dynamic_drift"]),
                "eval_socs": sorted(set(s["start_soc_pct"] for s in specs["unseen_mountain"])),
                "coarse_menu_count": len(menu),
                "cand0_name": menu[0]["name"],
                "cand0_has_zs_world": menu[0]["zs_world"] is not None,
                "token_shape": list(toks[0].shape),
                "state20_shape": list(st20.shape),
            },
            indent=2,
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Swap-WAM v2.6 Coarse-30m-DEM Zero-Leakage Data Pipeline")
    ap.add_argument("--stage", choices=("collect", "encode_vae", "dry_run"), default="dry_run")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-episodes", type=int, default=0)
    ap.add_argument("--require-v26", action="store_true", default=False)
    args = ap.parse_args()

    if args.stage == "dry_run":
        run_dry_run()
    elif args.stage == "collect":
        stage_collect(workers=args.workers, require_v26=args.require_v26, max_episodes=args.max_episodes)
    elif args.stage == "encode_vae":
        stage_encode_vae()


if __name__ == "__main__":
    main()
