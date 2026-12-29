"""Verify reduced-order physics backend BEFORE vs AFTER momentum-theory aero alignment
against the 80-point 500 Hz MuJoCo 3D benchmark table across 8 Zhushan bamboo sites.

Does NOT modify live zhushan_env/env_gym.py; loads the patched module from an isolated
temporary copy built by applying env_gym_aero_alignment.patch.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, "/data/bamboo_mujoco_sim")
from zhushan_env import env_gym as env_gym_before
from zhushan_env import spaces
import physics_layer as pl

CACHE_PATH = pathlib.Path(
    "/data/bamboo_mujoco_sim/zhushan_env/experiments/rl_discovery_out/mujoco_1lap_table_cache.json"
)
OUT_DIR = pathlib.Path(
    "/data/bamboo_mujoco_sim/zhushan_env/experiments/track3_alignment_showcase"
)
PATCH_PATH = OUT_DIR / "env_gym_aero_alignment.patch"
REPORT_PATH = OUT_DIR / "physics_alignment_report.json"

GRID_LOADS = (60.0, 75.0, 93.4)
GRID_SPEEDS = (9.5, 11.2, 12.6)
K_DRAG_PHYSICAL = 0.065


def load_patched_env_gym() -> Tuple[Any, tempfile.TemporaryDirectory]:
    td = tempfile.TemporaryDirectory(prefix="zhushan_patched_env_")
    td_path = pathlib.Path(td.name)
    src_env = pathlib.Path("/data/bamboo_mujoco_sim/zhushan_env/env_gym.py")
    dst_env = td_path / "env_gym_patched.py"
    shutil.copy2(src_env, dst_env)
    proc = subprocess.run(
        ["patch", "-p2", str(dst_env)],
        input=PATCH_PATH.read_text(encoding="utf-8"),
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        td.cleanup()
        raise RuntimeError(f"Failed to apply patch: {proc.stdout}\n{proc.stderr}")
    spec = importlib.util.spec_from_file_location("zhushan_env._env_gym_patched", str(dst_env))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "zhushan_env"
    sys.modules["zhushan_env._env_gym_patched"] = mod
    spec.loader.exec_module(mod)
    return mod, td


def eval_backend_on_records(mod: Any, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    results = []
    for r in records:
        env = mod.ZhushanSlingEnv(
            scene_id=r["scene_id"],
            backend="reduced",
            airframe="T100S",
            wind_ms=2.0,
            start_soc_pct=98.0,
            max_laps=1,
        )
        env.reset(seed=42)
        v_nom = float(env._phi.get("v_cruise", env._spec["v_cruise"]))
        speed_mult = float(r["v_ms"]) / v_nom
        speed_ratio = spaces.mult_to_speed_ratio(speed_mult)
        payload_ratio = spaces.kg_to_payload_ratio(float(r["q_kg"]), env.cap_kg)
        _, _, _, _, info = env.step(
            np.array([1.0, payload_ratio, speed_ratio], dtype=np.float32)
        )
        ls = info["lap_stats"]
        results.append(
            {
                "scene_id": r["scene_id"],
                "d_m": float(env.d_m),
                "dh_m": float(env.dh_m),
                "slope_far_deg": float(env.slope_far_deg),
                "q_kg": float(r["q_kg"]),
                "v_ms": float(r["v_ms"]),
                "speed_mult": float(speed_mult),
                "in_grid": bool(r["q_kg"] in GRID_LOADS and r["v_ms"] in GRID_SPEEDS),
                "clean": bool(r["swing_deg"] < 30.0 and r["min_clearance_m"] >= 2.0),
                "mj_tau_s": float(r["tau_s"]),
                "mj_e_wh": float(r["e_wh"]),
                "mj_dsoc_pp": float(r["dsoc_pp"]),
                "pred_tau_s": float(ls["lap_time_s"]),
                "pred_e_wh": float(ls["lap_energy_wh"]),
                "pred_dsoc_pp": float(ls["lap_soc_drop_pp"]),
            }
        )
        env.close()
    return results


def summarize_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    mj_t = np.array([x["mj_tau_s"] for x in rows])
    pr_t = np.array([x["pred_tau_s"] for x in rows])
    mj_e = np.array([x["mj_e_wh"] for x in rows])
    pr_e = np.array([x["pred_e_wh"] for x in rows])
    mj_d = np.array([x["mj_dsoc_pp"] for x in rows])
    pr_d = np.array([x["pred_dsoc_pp"] for x in rows])

    def _stats(pred: np.ndarray, true: np.ndarray) -> Dict[str, float]:
        err = pred - true
        rel = np.abs(err) / np.maximum(np.abs(true), 1e-6) * 100.0
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((true - np.mean(true)) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-9)
        return {
            "mae": round(float(np.mean(np.abs(err))), 3),
            "rmse": round(float(np.sqrt(np.mean(err ** 2))), 3),
            "bias": round(float(np.mean(err)), 3),
            "mape_pct": round(float(np.mean(rel)), 2),
            "max_rel_err_pct": round(float(np.max(rel)), 2),
            "r2": round(float(r2), 4),
        }

    # Speed monotonicity across every (scene_id, q_kg)
    by_sq: Dict[Tuple[str, float], Dict[float, Dict[str, Any]]] = {}
    for x in rows:
        by_sq.setdefault((x["scene_id"], x["q_kg"]), {})[x["v_ms"]] = x

    n_pairs = 0
    tau_mono_ok = 0
    dsoc_mono_ok = 0
    for d in by_sq.values():
        vs = sorted(d.keys())
        for i in range(len(vs) - 1):
            a, b = d[vs[i]], d[vs[i + 1]]
            n_pairs += 1
            if np.sign(b["mj_tau_s"] - a["mj_tau_s"]) == np.sign(b["pred_tau_s"] - a["pred_tau_s"]):
                tau_mono_ok += 1
            if np.sign(b["mj_dsoc_pp"] - a["mj_dsoc_pp"]) == np.sign(b["pred_dsoc_pp"] - a["pred_dsoc_pp"]):
                dsoc_mono_ok += 1

    # Speed curve summary (mean across all points at each speed)
    speed_curve = {}
    for v in GRID_SPEEDS:
        sub = [x for x in rows if abs(x["v_ms"] - v) < 1e-3]
        if sub:
            speed_curve[str(v)] = {
                "n": len(sub),
                "mj_tau_mean": round(float(np.mean([x["mj_tau_s"] for x in sub])), 2),
                "pred_tau_mean": round(float(np.mean([x["pred_tau_s"] for x in sub])), 2),
                "mj_dsoc_mean": round(float(np.mean([x["mj_dsoc_pp"] for x in sub])), 2),
                "pred_dsoc_mean": round(float(np.mean([x["pred_dsoc_pp"] for x in sub])), 2),
                "mj_e_mean": round(float(np.mean([x["mj_e_wh"] for x in sub])), 1),
                "pred_e_mean": round(float(np.mean([x["pred_e_wh"] for x in sub])), 1),
            }

    return {
        "n_points": len(rows),
        "tau_s": _stats(pr_t, mj_t),
        "e_wh": _stats(pr_e, mj_e),
        "dsoc_pp": _stats(pr_d, mj_d),
        "monotonicity_vs_speed": {
            "n_adjacent_pairs": n_pairs,
            "tau_agree": tau_mono_ok,
            "tau_agree_pct": round(100.0 * tau_mono_ok / max(n_pairs, 1), 1),
            "dsoc_agree": dsoc_mono_ok,
            "dsoc_agree_pct": round(100.0 * dsoc_mono_ok / max(n_pairs, 1), 1),
        },
        "speed_curve": speed_curve,
    }


def run_loso_cv(ok_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Leave-One-Site-Out cross-validation of the momentum-theory alignment model."""
    e0 = env_gym_before.ZhushanSlingEnv(scene_id="A0060_S0047", backend="reduced", airframe="T100S", wind_ms=2.0)
    v_nom = float(e0._phi.get("v_cruise", e0._spec["v_cruise"]))
    m_empty = float(e0._phi["empty_kg"])
    cap_kg = float(e0.cap_kg)
    q_ref = 0.78 * cap_kg
    e0.close()

    grid_rows = []
    for r in ok_records:
        if not (r["q_kg"] in GRID_LOADS and r["v_ms"] in GRID_SPEEDS):
            continue
        env = env_gym_before.ZhushanSlingEnv(scene_id=r["scene_id"], backend="reduced", airframe="T100S", wind_ms=2.0)
        env.reset(seed=42)
        tau0, e0_wh = pl.predict_lap_physics(env.d_m, env.dh_m, env.slope_far_deg, env.elev_base_m, env.wind_ms, r["q_kg"], env._phi)
        grid_rows.append(
            {
                "scene_id": r["scene_id"],
                "d_m": float(env.d_m),
                "q_kg": float(r["q_kg"]),
                "v_ms": float(r["v_ms"]),
                "sm": float(r["v_ms"]) / v_nom,
                "clean": bool(r["swing_deg"] < 30.0 and r["min_clearance_m"] >= 2.0),
                "mj_tau_s": float(r["tau_s"]),
                "mj_e_wh": float(r["e_wh"]),
                "mj_dsoc_pp": float(r["dsoc_pp"]),
                "base_tau": float(tau0),
                "base_e": float(e0_wh),
                "nominal_kwh": float(env.nominal_kwh),
            }
        )
        env.close()

    def _pred(pt_p, pe_p, data):
        s_t, c_td, alpha_t = pt_p
        s_e, c_ed, alpha_e, w_empty = pe_p
        r_ref = (1.0 - w_empty) + w_empty * (m_empty / (m_empty + q_ref)) ** 1.5
        pt, pe, pd = [], [], []
        for x in data:
            f_raw = (2.0 * x["d_m"] / v_nom) / max(x["base_tau"], 20.0)
            f_ct = float(np.clip(alpha_t * f_raw, 0.05, 0.85))
            f_ce = float(np.clip(alpha_e * f_raw, 0.05, 0.85))
            sm = x["sm"]
            tm = (s_t + c_td * (f_raw - 0.50)) * ((1.0 - f_ct) + f_ct / sm)
            rm = ((1.0 - w_empty) + w_empty * (m_empty / (m_empty + x["q_kg"])) ** 1.5) / r_ref
            em = (s_e + c_ed * (f_raw - 0.50)) * rm * ((1.0 - f_ce) + f_ce * ((1.0 - K_DRAG_PHYSICAL) / sm + K_DRAG_PHYSICAL * (sm ** 2)))
            t_p = x["base_tau"] * tm
            e_p = x["base_e"] * em
            pt.append(t_p)
            pe.append(e_p)
            pd.append(float(pl.soc_drop(e_p, 98.0, nominal_kwh=x["nominal_kwh"])))
        return np.array(pt), np.array(pe), np.array(pd)

    scenes = sorted(set(x["scene_id"] for x in grid_rows))
    val_rows = []
    for hold in scenes:
        tr = [x for x in grid_rows if x["scene_id"] != hold and x["clean"]]
        va = [x for x in grid_rows if x["scene_id"] == hold]
        mt = np.array([x["mj_tau_s"] for x in tr])
        me = np.array([x["mj_e_wh"] for x in tr])
        rt = minimize(lambda p: np.mean(((_pred(p, [1.0, 0.0, 0.9, 0.5], tr)[0] - mt) / mt) ** 2), [1.05, 0.3, 0.75], bounds=[(0.85, 1.25), (-0.5, 0.8), (0.3, 1.3)])
        re = minimize(lambda p: np.mean(((_pred(rt.x, p, tr)[1] - me) / me) ** 2), [1.05, 0.3, 1.0, 0.5], bounds=[(0.85, 1.25), (-0.5, 0.8), (0.3, 1.4), (0.0, 0.80)])
        pt, pe, pd = _pred(rt.x, re.x, va)
        for x, t_p, e_p, d_p in zip(va, pt, pe, pd):
            val_rows.append(
                {
                    "scene_id": x["scene_id"],
                    "q_kg": x["q_kg"],
                    "v_ms": x["v_ms"],
                    "mj_tau_s": x["mj_tau_s"],
                    "mj_e_wh": x["mj_e_wh"],
                    "mj_dsoc_pp": x["mj_dsoc_pp"],
                    "pred_tau_s": float(t_p),
                    "pred_e_wh": float(e_p),
                    "pred_dsoc_pp": float(d_p),
                }
            )
    return summarize_metrics(val_rows)


def check_multilap_s0047(mod_before: Any, mod_after: Any) -> Dict[str, Any]:
    """Compare multi-lap economic cliff on A0060_S0047: Human (93.4, 11.2) vs RL (93.4, 12.6)."""
    def _run(mod: Any, q_kg: float, v_ms: float, n_laps: int) -> Dict[str, Any]:
        env = mod.ZhushanSlingEnv(scene_id="A0060_S0047", backend="reduced", airframe="T100S", wind_ms=2.0, start_soc_pct=98.0, max_laps=6)
        env.reset(seed=42)
        v_nom = float(env._phi.get("v_cruise", env._spec["v_cruise"]))
        act = np.array([1.0, spaces.kg_to_payload_ratio(q_kg, env.cap_kg), spaces.mult_to_speed_ratio(v_ms / v_nom)], dtype=np.float32)
        laps_done = 0
        failed = False
        for _ in range(n_laps):
            _, _, term, trunc, info = env.step(act)
            laps_done += 1
            if term or trunc:
                failed = not bool(info.get("success", True))
                break
        if not failed:
            env.step(np.array([-1.0, 0.5, 0.5], dtype=np.float32))
        tot_t = float(env._t_s + env.tau_swap_s)
        net_p = float(env._cum_profit_yuan)
        pph = net_p / (tot_t / 3600.0) if tot_t > 0 else 0.0
        out = {
            "laps_completed": laps_done,
            "flight_s": round(float(env._t_s), 1),
            "total_time_s": round(tot_t, 1),
            "end_soc_pct": round(float(env._soc_pct), 2),
            "net_profit_yuan": round(net_p, 2),
            "profit_per_hour": round(pph, 1),
            "low_soc_forced_land": failed,
        }
        env.close()
        return out

    return {
        "mujoco_500hz_truth": {
            "human_2lap_11.2": {"laps_completed": 2, "total_time_s": 420.4, "end_soc_pct": 39.0, "net_profit_yuan": 6.58, "profit_per_hour": 56.3, "low_soc_forced_land": False},
            "rl_3lap_12.6": {"laps_completed": 3, "total_time_s": 551.7, "end_soc_pct": 13.4, "net_profit_yuan": 20.13, "profit_per_hour": 131.3, "low_soc_forced_land": False},
        },
        "reduced_before": {
            "human_2lap_11.2": _run(mod_before, 93.4, 11.2, 2),
            "human_3lap_11.2_attempt": _run(mod_before, 93.4, 11.2, 3),
            "rl_3lap_12.6": _run(mod_before, 93.4, 12.6, 3),
        },
        "reduced_after": {
            "human_2lap_11.2": _run(mod_after, 93.4, 11.2, 2),
            "human_3lap_11.2_attempt": _run(mod_after, 93.4, 11.2, 3),
            "rl_3lap_12.6": _run(mod_after, 93.4, 12.6, 3),
        },
    }


def benchmark_speed(mod_after: Any) -> Dict[str, Any]:
    from gymnasium.utils.env_checker import check_env
    env = mod_after.ZhushanSlingEnv(backend="reduced", airframe="T100S", max_laps=6, wind_ms=4.0)
    check_env(env, skip_render_check=True)
    act_cont = np.array([1.0, 0.65, 0.5], dtype=np.float32)
    act_swap = np.array([-1.0, 0.5, 0.5], dtype=np.float32)
    for _ in range(10):
        env.reset(seed=1)
        env.step(act_cont)
    n_ep = 200
    t0 = time.perf_counter()
    for i in range(n_ep):
        env.reset(seed=i)
        for k in range(4):
            _, _, term, trunc, _ = env.step(act_cont if k < 3 else act_swap)
            if term or trunc:
                break
    ms_per_ep = (time.perf_counter() - t0) * 1000.0 / n_ep
    env.close()
    return {
        "gymnasium_check_env_passed": True,
        "ms_per_episode": round(float(ms_per_ep), 4),
        "meets_lt_0.5ms_budget": bool(ms_per_ep < 0.5),
    }


def main() -> None:
    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    ok_records = [r for r in cache if r["ok"]]
    grid_records = [r for r in ok_records if r["q_kg"] in GRID_LOADS and r["v_ms"] in GRID_SPEEDS]
    clean_grid_records = [r for r in grid_records if r["swing_deg"] < 30.0 and r["min_clearance_m"] >= 2.0]

    mod_after, td = load_patched_env_gym()
    try:
        before_all = eval_backend_on_records(env_gym_before, ok_records)
        after_all = eval_backend_on_records(mod_after, ok_records)

        before_grid = [x for x in before_all if x["in_grid"]]
        after_grid = [x for x in after_all if x["in_grid"]]
        before_clean = [x for x in before_grid if x["clean"]]
        after_clean = [x for x in after_grid if x["clean"]]

        loso_cv = run_loso_cv(ok_records)
        s0047_cliff = check_multilap_s0047(env_gym_before, mod_after)
        compat = benchmark_speed(mod_after)

        # Per-site breakdown on grid_records
        per_site = {}
        for s in sorted(set(x["scene_id"] for x in after_grid)):
            b_sub = [x for x in before_grid if x["scene_id"] == s]
            a_sub = [x for x in after_grid if x["scene_id"] == s]
            per_site[s] = {
                "d_m": a_sub[0]["d_m"],
                "dh_m": a_sub[0]["dh_m"],
                "slope_far_deg": a_sub[0]["slope_far_deg"],
                "before": summarize_metrics(b_sub),
                "after": summarize_metrics(a_sub),
            }

        report = {
            "formula": {
                "description": "Momentum-theory heavy-lift rotorcraft speed-energy alignment (hover-induced ~1/v + quadratic parasitic drag ~v^2 + unloaded-outbound/loaded-inbound mass weighting)",
                "k_drag_physical": K_DRAG_PHYSICAL,
                "params": {
                    "s_tau": 1.0656, "c_tau_f": 0.3817, "alpha_tau": 0.7732,
                    "s_e": 1.0699, "c_e_f": 0.3103, "alpha_e": 1.0945,
                    "w_empty": 0.6518, "k_drag": K_DRAG_PHYSICAL,
                },
                "equations": {
                    "f_raw": "(2 * d_m / v_nom) / max(tau_base_s, 20.0)",
                    "tau_mult": "(1.0656 + 0.3817 * (f_raw - 0.50)) * ((1 - f_ct) + f_ct / sm), f_ct = clip(0.7732 * f_raw, 0.05, 0.85)",
                    "r_mass": "((1 - 0.6518) + 0.6518 * (m_empty / (m_empty + q))^1.5) / r_mass(q_ref)",
                    "e_mult": "(1.0699 + 0.3103 * (f_raw - 0.50)) * r_mass * ((1 - f_ce) + f_ce * ((1 - 0.065)/sm + 0.065 * sm^2)), f_ce = clip(1.0945 * f_raw, 0.05, 0.85)",
                },
            },
            "dataset_counts": {
                "cache_total": len(cache),
                "mujoco_ok_total": len(ok_records),
                "mujoco_not_ok": len(cache) - len(ok_records),
                "grid_8x3x3_ok": len(grid_records),
                "grid_clean_ok": len(clean_grid_records),
                "excluded_snag_note": "2 points on A0058_S0132 (>35deg steep ridge) at v=11.2m/s had 90deg bundle terrain snag (clr=0.62m); reported both with and without them.",
            },
            "grid_8x3x3_all_ok": {
                "before": summarize_metrics(before_grid),
                "after": summarize_metrics(after_grid),
            },
            "grid_8x3x3_clean": {
                "before": summarize_metrics(before_clean),
                "after": summarize_metrics(after_clean),
            },
            "all_ok_including_real_pilot": {
                "before": summarize_metrics(before_all),
                "after": summarize_metrics(after_all),
            },
            "loso_cv_8sites_grid": loso_cv,
            "s0047_multilap_cliff_check": s0047_cliff,
            "gymnasium_and_speed_check": compat,
            "per_site_grid": per_site,
            "scatter_points_grid": [
                {
                    "scene_id": a["scene_id"], "q_kg": a["q_kg"], "v_ms": a["v_ms"], "clean": a["clean"],
                    "mj_tau_s": round(a["mj_tau_s"], 2), "before_tau_s": round(b["pred_tau_s"], 2), "after_tau_s": round(a["pred_tau_s"], 2),
                    "mj_dsoc_pp": round(a["mj_dsoc_pp"], 2), "before_dsoc_pp": round(b["pred_dsoc_pp"], 2), "after_dsoc_pp": round(a["pred_dsoc_pp"], 2),
                    "mj_e_wh": round(a["mj_e_wh"], 1), "before_e_wh": round(b["pred_e_wh"], 1), "after_e_wh": round(a["pred_e_wh"], 1),
                }
                for b, a in zip(before_grid, after_grid)
            ],
        }
        REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        # Print clean summary
        print("=" * 72)
        print("PHYSICS ALIGNMENT VERIFICATION: REDUCED vs 500 Hz MUJOCO")
        print("=" * 72)
        for label, grp in [
            ("8x3x3 Grid All-OK (N=69)", report["grid_8x3x3_all_ok"]),
            ("8x3x3 Grid Clean (N=67)", report["grid_8x3x3_clean"]),
        ]:
            b, a = grp["before"], grp["after"]
            bt, at = b["tau_s"], a["tau_s"]
            bd, ad = b["dsoc_pp"], a["dsoc_pp"]
            bm, am = b["monotonicity_vs_speed"], a["monotonicity_vs_speed"]
            print(f"\n[{label}]")
            print(f"  tau_s   BEFORE: MAE={bt['mae']:5.2f}s  MAPE={bt['mape_pct']:5.2f}%  Bias={bt['bias']:+6.2f}s  R2={bt['r2']:.4f}")
            print(f"  tau_s   AFTER : MAE={at['mae']:5.2f}s  MAPE={at['mape_pct']:5.2f}%  Bias={at['bias']:+6.2f}s  R2={at['r2']:.4f}")
            print(f"  dsoc_pp BEFORE: MAE={bd['mae']:5.2f}pp MAPE={bd['mape_pct']:5.2f}%  Bias={bd['bias']:+6.2f}pp R2={bd['r2']:.4f}")
            print(f"  dsoc_pp AFTER : MAE={ad['mae']:5.2f}pp MAPE={ad['mape_pct']:5.2f}%  Bias={ad['bias']:+6.2f}pp R2={ad['r2']:.4f}")
            print(f"  Mono dsoc vs v: BEFORE={bm['dsoc_agree']}/{bm['n_adjacent_pairs']} ({bm['dsoc_agree_pct']}%) -> AFTER={am['dsoc_agree']}/{am['n_adjacent_pairs']} ({am['dsoc_agree_pct']}%)")
        lt, ld = loso_cv["tau_s"], loso_cv["dsoc_pp"]
        print("\n[LOSO-CV 8 sites (N=69)]")
        print(f"  tau_s   : MAE={lt['mae']:.2f}s  MAPE={lt['mape_pct']:.2f}%  Bias={lt['bias']:+.2f}s  R2={lt['r2']:.4f}")
        print(f"  dsoc_pp : MAE={ld['mae']:.2f}pp MAPE={ld['mape_pct']:.2f}%  Bias={ld['bias']:+.2f}pp  R2={ld['r2']:.4f}")
        print("\n[S0047 Multi-Lap Cliff Check]")
        print(json.dumps(s0047_cliff, ensure_ascii=False, indent=2))
        print(f"\n[Gymnasium check_env & speed]: {compat}")
        print(f"Saved report -> {REPORT_PATH}")
    finally:
        td.cleanup()


if __name__ == "__main__":
    main()
