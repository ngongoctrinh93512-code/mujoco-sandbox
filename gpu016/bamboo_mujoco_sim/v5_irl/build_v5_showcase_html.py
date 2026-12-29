#!/usr/bin/env python3
"""Build 100% self-contained single-file executive HTML showcase for V5.0.

V5.0: Rust (1987) / MaxEnt-IRL Rational-Pilot 3-Layer Closed Loop.
Produces `/data/bamboo_mujoco_sim/v5_irl/竹山吊运_V5_理性飞手闭环展示.html`
with zero external CDN / URL dependencies, embedded MuJoCo multi-lap replay,
and a live in-browser 51-state Rust (1987) Bellman solver (< 2 ms).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

DEFAULT_V5_DIR = Path("/data/bamboo_mujoco_sim/v5_irl")
DEFAULT_RESULTS_PATH = DEFAULT_V5_DIR / "v5_results.json"
DEFAULT_BELLMAN_DEMO = DEFAULT_V5_DIR / "mujoco_closed_loop_bellman.json"
DEFAULT_SMOKE_DEMO = DEFAULT_V5_DIR / "mujoco_closed_loop_smoke4.json"
DEFAULT_SCENE_META = DEFAULT_V5_DIR / "scenes" / "case80505_v5" / "scene_meta.json"
DEFAULT_OUTPUT_HTML = DEFAULT_V5_DIR / "竹山吊运_V5_理性飞手闭环展示.html"

# Frozen engineering fallback parameters matching table4_eng_params.csv / selection_layer.py
DEFAULT_ENG_PARAMS: Dict[str, Any] = {
    "tau_0_s": 74.6,
    "v_student_ms": 11.98,
    "q_student_kg": 70.4,
    "p_eff_kw": 11.0,
    "usable_kwh_student": 1.919,
    "tau_lap_ref_s": 116.3,
    "ref_uav_250m_yuan_t": 76.2,
    "ref_aircraft_yuan_t": 35.0,
    "ref_pilot_yuan_t": 26.2,
    "c_crew_yuan_t": 15.0,
    "c_fuel_yuan": 8.0,
    "c_bat_yuan": 10.66,
    "c_swap_yuan": 18.66,
    "uav_price_yuan": 30000.0,
    "uav_life_h": 3000.0,
    "pilot_daily_yuan": 400.0,
    "pilot_hours_day": 7.0,
    "tau_swap_s": 90.0,
    "sortie_overhead_s": 45.0,
    "tri_cap_kg": 500.0,
    "tri_v_loaded_ms": 20.0 / 3.6,
    "tri_v_empty_ms": 8.0 / 3.6,
    "tri_daily_yuan": 400.0,
    "tri_hours_day": 8.0,
    "tri_load_s": 180.0,
    "tri_unload_s": 120.0,
    "tri_road_winding": 1.80,
    "tri_base_depot_m": 300.0,
    "b_M0": 0.169,
    "k_M": 0.046,
    "mu_chute": 0.35,
    "slope_clip_deg": 45.0,
    "path_tortuosity": 1.25,
    "tri_mud_mult": 2.0,
    "manual_wet_mult": 1.65,
    "rain_halt_prob": 0.45,
    "b_start_default": 98.0,
    "b_min_hard_pct": 8.0,
}


def _round_obj(obj: Any, ndigits: int = 5) -> Any:
    if isinstance(obj, float):
        if not np.isfinite(obj):
            return 0.0
        return round(obj, ndigits)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return round(v, ndigits) if np.isfinite(v) else 0.0
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _round_obj(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_obj(v, ndigits) for v in obj]
    return obj


def _load_eng_params(results_dir: Path) -> Dict[str, Any]:
    params = dict(DEFAULT_ENG_PARAMS)
    try:
        if str(results_dir) not in sys.path:
            sys.path.insert(0, str(results_dir))
        import selection_layer as sl  # type: ignore

        loaded = sl.load_eng_params()
        params.update(loaded)
    except Exception:
        pass
    return params


def _extract_terrain_profile(
    scene_meta_path: Optional[Path],
    mj_raw: Dict[str, Any],
) -> Dict[str, Any]:
    """Extract 2D valley elevation cross-section along y=0 from case80505 z_grid.npy."""
    telemetry = mj_raw.get("telemetry") or []
    laps = mj_raw.get("laps_summary") or mj_raw.get("laps") or []

    # Fallback anchors from telemetry / laps
    pad_a_fallback = [0.0, 0.0, 124.52]
    pad_b_fallback = [255.09, 0.0, 74.08]
    if telemetry:
        t0 = telemetry[0]
        u0 = t0.get("uav_pos")
        b0 = t0.get("bundle_pos")
        if isinstance(u0, list) and len(u0) >= 3:
            pad_a_fallback = [float(u0[0]), float(u0[1]), float(u0[2]) - 1.45]
        if isinstance(b0, list) and len(b0) >= 3:
            pad_b_fallback = [float(b0[0]), float(b0[1]), float(b0[2]) - 0.85]
    if laps and isinstance(laps[0], dict):
        dm = float(laps[0].get("d_m", pad_b_fallback[0]))
        dhm = float(laps[0].get("dh_m", pad_b_fallback[2] - pad_a_fallback[2]))
        pad_b_fallback[0] = dm
        pad_b_fallback[2] = pad_a_fallback[2] + dhm

    if scene_meta_path is not None and scene_meta_path.exists():
        try:
            sm = json.loads(scene_meta_path.read_text(encoding="utf-8"))
            zg_path = Path(sm.get("z_grid_path", scene_meta_path.parent / "z_grid.npy"))
            if not zg_path.exists():
                zg_path = scene_meta_path.parent / "z_grid.npy"
            if zg_path.exists():
                zg = np.load(zg_path)
                xs = np.linspace(float(sm["x_min"]), float(sm["x_max"]), int(sm["nx"]))
                ys = np.linspace(float(sm["y_min"]), float(sm["y_max"]), int(sm["ny"]))
                iy0 = int(np.argmin(np.abs(ys - 0.0)))
                pad_a = [float(v) for v in sm.get("pad_A", pad_a_fallback)]
                pad_b = [float(v) for v in sm.get("pad_B", pad_b_fallback)]
                x_lo = min(pad_a[0], pad_b[0]) - 35.0
                x_hi = max(pad_a[0], pad_b[0]) + 35.0
                mask = (xs >= x_lo) & (xs <= x_hi)
                prof = [
                    [round(float(x), 2), round(float(z), 2)]
                    for x, z in zip(xs[mask], zg[iy0, mask])
                ]
                return {
                    "source": str(zg_path.name),
                    "z_origin": round(float(sm.get("z_origin", 508.73)), 2),
                    "pad_A": [round(v, 2) for v in pad_a],
                    "pad_B": [round(v, 2) for v in pad_b],
                    "profile": prof,
                }
        except Exception:
            pass

    # Smooth fallback curve between pad_A and pad_B
    xa, za = pad_a_fallback[0], pad_a_fallback[2]
    xb, zb = pad_b_fallback[0], pad_b_fallback[2]
    x_grid = np.linspace(min(xa, xb) - 35.0, max(xa, xb) + 35.0, 65)
    prof = []
    span = max(xb - xa, 1.0)
    for x in x_grid:
        u = (x - xa) / span
        base = za + (zb - za) * u
        sag = -6.0 * np.sin(np.pi * np.clip(u, 0.0, 1.0)) if 0.0 <= u <= 1.0 else 0.0
        prof.append([round(float(x), 2), round(float(base + sag), 2)])
    return {
        "source": "interpolated_fallback",
        "z_origin": 508.73,
        "pad_A": [round(v, 2) for v in pad_a_fallback],
        "pad_B": [round(v, 2) for v in pad_b_fallback],
        "profile": prof,
    }


def _resolve_mujoco_demo_path(explicit_path: Optional[Path]) -> Path:
    if explicit_path is not None:
        if not explicit_path.exists():
            raise FileNotFoundError(f"MuJoCo demo JSON not found: {explicit_path}")
        return explicit_path
    if DEFAULT_BELLMAN_DEMO.exists():
        return DEFAULT_BELLMAN_DEMO
    if DEFAULT_SMOKE_DEMO.exists():
        return DEFAULT_SMOKE_DEMO
    raise FileNotFoundError(
        f"Neither {DEFAULT_BELLMAN_DEMO} nor {DEFAULT_SMOKE_DEMO} exists."
    )


def _normalize_mujoco_demo(mj_raw: Dict[str, Any], demo_path: Path, terrain: Dict[str, Any]) -> Dict[str, Any]:
    laps = mj_raw.get("laps_summary") or mj_raw.get("laps") or []
    tel_raw = mj_raw.get("telemetry") or []
    tel_compact: List[Dict[str, Any]] = []
    for pt in tel_raw:
        tel_compact.append({
            "t_s": round(float(pt.get("t_s", 0.0)), 2),
            "lap": int(pt.get("lap", 1)),
            "phase": str(pt.get("phase", "ARMING")),
            "uav_pos": [round(float(v), 2) for v in pt.get("uav_pos", [0.0, 0.0, 125.0])],
            "bundle_pos": [round(float(v), 2) for v in pt.get("bundle_pos", [255.0, 0.0, 75.0])],
            "hook_pos": [round(float(v), 2) for v in pt.get("hook_pos", [0.0, 0.0, 124.0])],
            "is_loaded": bool(pt.get("is_loaded", False)),
            "swing_deg": round(float(pt.get("swing_deg", 0.0)), 2),
            "power_kw": round(float(pt.get("power_kw", 0.0)), 2),
            "energy_wh": round(float(pt.get("energy_wh", 0.0)), 2),
            "soc_pct": round(float(pt.get("soc_pct", 99.0)), 2),
            "v_cont": round(float(pt.get("v_cont", 0.0)), 3),
            "v_swap": round(float(pt.get("v_swap", 0.0)), 3),
            "p_cont": round(float(pt.get("p_cont", 1.0)), 4),
            "cum_profit_yuan": round(float(pt.get("cum_profit_yuan", 0.0)), 2),
        })

    return {
        "source_filename": demo_path.name,
        "success": bool(mj_raw.get("success", True)),
        "failure_reason": str(mj_raw.get("failure_reason", "")),
        "airframe": str(mj_raw.get("airframe", "T100S")),
        "scene_id": str(mj_raw.get("scene_id", "case80505_v5")),
        "n_laps_completed": int(mj_raw.get("n_laps_completed", len(laps))),
        "cycle_time_s": round(float(mj_raw.get("cycle_time_s", 0.0)), 2),
        "total_flight_s": round(float(mj_raw.get("total_flight_s", 0.0)), 2),
        "swap_s": round(float(mj_raw.get("swap_s", 90.0)), 1),
        "total_energy_Wh": round(float(mj_raw.get("total_energy_Wh", 0.0)), 2),
        "mean_power_kW": round(float(mj_raw.get("mean_power_kW", 0.0)), 2),
        "start_soc_pct": round(float(mj_raw.get("start_soc_pct", 99.0)), 2),
        "end_soc_pct": round(float(mj_raw.get("end_soc_pct", 34.0)), 2),
        "soc_drop_pp": round(float(mj_raw.get("soc_drop_pp", 0.0)), 2),
        "loaded_max_swing_deg": round(float(mj_raw.get("loaded_max_swing_deg", 0.0)), 2),
        "max_swing_deg": round(float(mj_raw.get("max_swing_deg", 0.0)), 2),
        "max_tension_N": round(float(mj_raw.get("max_tension_N", 0.0)), 1),
        "min_clearance_m": round(float(mj_raw.get("min_clearance_m", 0.0)), 2),
        "c_bat_yuan": round(float(mj_raw.get("c_bat_yuan", 10.66)), 2),
        "c_fuel_yuan": round(float(mj_raw.get("c_fuel_yuan", 8.0)), 2),
        "c_swap_yuan": round(float(mj_raw.get("c_swap_yuan", 18.66)), 2),
        "cum_profit_yuan": round(float(mj_raw.get("cum_profit_yuan", 0.0)), 2),
        "laps_summary": _round_obj(laps, 4),
        "telemetry": tel_compact,
        "terrain": terrain,
    }


def _safe_json_for_script(obj: Any) -> str:
    s = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return s.replace("</script>", "<\\/script>").replace("<!--", "<\\!--")


def build_showcase_html(
    results_path: Path,
    mujoco_demo_path: Optional[Path],
    output_path: Path,
    scene_meta_path: Optional[Path] = DEFAULT_SCENE_META,
) -> Tuple[Path, Dict[str, Any]]:
    if not results_path.exists():
        raise FileNotFoundError(f"v5_results.json not found: {results_path}")
    v5_raw = json.loads(results_path.read_text(encoding="utf-8"))

    demo_path = _resolve_mujoco_demo_path(mujoco_demo_path)
    mj_raw = json.loads(demo_path.read_text(encoding="utf-8"))

    eng_params = _load_eng_params(results_path.parent)
    dry_cal = v5_raw.get("test3_rain_shock", {}).get("dry_calibration", {})
    t4_data = v5_raw.get("test4_distance_band_and_120kg", {})
    eng_params["b_M0"] = float(t4_data.get("b_M0", dry_cal.get("b_M0", eng_params["b_M0"])))
    eng_params["gamma"] = float(t4_data.get("gamma", dry_cal.get("gamma", 0.028)))

    # Ensure Future120_215kwh & T100_mass_scaled exist cleanly for sandbox
    phi_models = dict(v5_raw.get("phi_models", {}))
    if "Future120" in phi_models and "Future120_215kwh" not in phi_models:
        f215 = dict(phi_models["Future120"])
        f215["nominal_kwh"] = 2.1525
        phi_models["Future120_215kwh"] = f215
    v5_payload = dict(v5_raw)
    v5_payload["phi_models"] = phi_models
    v5_payload["eng_params"] = eng_params

    terrain = _extract_terrain_profile(scene_meta_path, mj_raw)
    mj_payload = _normalize_mujoco_demo(mj_raw, demo_path, terrain)

    # Round floats mildly in v5_payload to keep single-file HTML fast & compact while preserving precision
    v5_json_str = _safe_json_for_script(_round_obj(v5_payload, 6))
    mj_json_str = _safe_json_for_script(mj_payload)

    html = HTML_TEMPLATE.replace("__V5_DATA_JSON__", v5_json_str).replace("__MJ_DEMO_JSON__", mj_json_str)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")

    summary = {
        "output_path": str(output_path),
        "size_bytes": output_path.stat().st_size,
        "results_path": str(results_path),
        "mujoco_demo_path": str(demo_path),
        "n_telemetry": len(mj_payload["telemetry"]),
        "n_laps_demo": mj_payload["n_laps_completed"],
    }
    return output_path, summary


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>竹山毛竹无人机吊运 · V5.0 MuJoCo 物理与理性飞手三层闭环平台</title>
<style>
:root {
  --bg-void: #080d19;
  --bg-base: #0c1424;
  --bg-card: #121c31;
  --bg-elev: #17243d;
  --bg-inset: #0a101d;
  --border: #233452;
  --border-hi: #344d78;
  --text: #f1f5f9;
  --text-dim: #cbd5e1;
  --text-muted: #94a3b8;
  --emerald: #10b981;
  --emerald-dim: rgba(16, 185, 129, 0.16);
  --mint: #34d399;
  --amber: #f59e0b;
  --amber-dim: rgba(245, 158, 11, 0.16);
  --gold: #fbbf24;
  --cyan: #38bdf8;
  --cyan-dim: rgba(56, 189, 248, 0.15);
  --rose: #f43f5e;
  --rose-dim: rgba(244, 63, 94, 0.15);
  --indigo: #818cf8;
  --radius: 12px;
  --radius-sm: 8px;
  --shadow: 0 12px 28px rgba(0, 0, 0, 0.35);
}

* { box-sizing: border-box; margin: 0; padding: 0; }
html, body {
  background: radial-gradient(1200px 600px at 15% -10%, rgba(16,185,129,0.10), transparent 55%),
              radial-gradient(900px 500px at 88% -5%, rgba(245,158,11,0.08), transparent 50%),
              var(--bg-void);
  color: var(--text);
  font-family: "PingFang SC", "Microsoft YaHei", "WenQuanYi Zen Hei", "Noto Sans CJK SC", system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
  min-height: 100vh;
}

.num { font-variant-numeric: tabular-nums; }

.shell {
  max-width: 1460px;
  margin: 0 auto;
  padding: 18px 22px 48px;
}

/* Hero Banner */
.hero {
  background: linear-gradient(135deg, rgba(18, 28, 49, 0.96) 0%, rgba(12, 20, 36, 0.98) 100%);
  border: 1px solid var(--border);
  border-top: 3px solid var(--emerald);
  border-radius: 14px;
  padding: 20px 24px;
  box-shadow: var(--shadow);
  display: flex;
  flex-wrap: wrap;
  gap: 16px;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 16px;
}
.hero-left { max-width: 900px; }
.hero-eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--mint);
  background: var(--emerald-dim);
  border: 1px solid rgba(16,185,129,0.35);
  padding: 3px 10px;
  border-radius: 999px;
  margin-bottom: 8px;
}
.hero h1 {
  font-size: clamp(20px, 2.3vw, 27px);
  font-weight: 800;
  letter-spacing: -0.01em;
  color: var(--text);
  margin-bottom: 6px;
}
.hero-sub {
  font-size: 13.5px;
  color: var(--text-dim);
}
.hero-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  justify-content: flex-end;
  max-width: 440px;
}
.chip {
  font-size: 12px;
  color: var(--text-dim);
  background: var(--bg-inset);
  border: 1px solid var(--border);
  padding: 5px 10px;
  border-radius: 8px;
  white-space: nowrap;
}
.chip strong { color: var(--gold); font-weight: 700; }

/* KPI Grid */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 14px;
  margin-bottom: 16px;
}
.kpi-card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 14px 16px;
  position: relative;
  overflow: hidden;
  transition: border-color 0.2s, transform 0.15s;
}
.kpi-card:hover { border-color: var(--border-hi); transform: translateY(-1px); }
.kpi-card::before {
  content: "";
  position: absolute;
  top: 0; left: 0; right: 0; height: 3px;
  background: var(--emerald);
}
.kpi-card.amber::before { background: var(--amber); }
.kpi-card.cyan::before { background: var(--cyan); }
.kpi-card.mint::before { background: var(--mint); }
.kpi-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  margin-bottom: 6px;
}
.kpi-title { font-size: 12.5px; font-weight: 600; color: var(--text-muted); }
.kpi-val {
  font-size: clamp(20px, 2vw, 25px);
  font-weight: 800;
  color: var(--text);
  line-height: 1.2;
  margin-bottom: 6px;
}
.kpi-desc { font-size: 12px; color: var(--text-dim); line-height: 1.45; }

/* Badges & Pills */
.pill {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-size: 11px;
  font-weight: 700;
  padding: 2px 8px;
  border-radius: 999px;
  white-space: nowrap;
}
.pill-emerald { background: var(--emerald-dim); color: var(--mint); border: 1px solid rgba(16,185,129,0.4); }
.pill-amber { background: var(--amber-dim); color: var(--gold); border: 1px solid rgba(245,158,11,0.45); }
.pill-rose { background: var(--rose-dim); color: #fda4af; border: 1px solid rgba(244,63,94,0.45); }
.pill-cyan { background: var(--cyan-dim); color: #7dd3fc; border: 1px solid rgba(56,189,248,0.4); }
.pill-slate { background: rgba(148,163,184,0.14); color: var(--text-dim); border: 1px solid rgba(148,163,184,0.3); }

/* Sticky Tab Nav */
.tab-nav {
  position: sticky;
  top: 8px;
  z-index: 40;
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  background: rgba(12, 20, 36, 0.92);
  backdrop-filter: blur(10px);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 8px;
  margin-bottom: 18px;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
}
.tab-btn {
  flex: 1 1 200px;
  appearance: none;
  background: transparent;
  border: 1px solid transparent;
  color: var(--text-muted);
  font-family: inherit;
  font-size: 13.5px;
  font-weight: 700;
  padding: 10px 14px;
  border-radius: 8px;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  transition: all 0.16s ease;
}
.tab-btn:hover { color: var(--text); background: rgba(255,255,255,0.04); }
.tab-btn.active {
  background: linear-gradient(135deg, rgba(16,185,129,0.22), rgba(16,185,129,0.10));
  color: var(--mint);
  border-color: rgba(16,185,129,0.55);
  box-shadow: inset 0 0 12px rgba(16,185,129,0.12);
}
.tab-panel { display: none; animation: fadeIn 0.2s ease; }
.tab-panel.active { display: block; }
@keyframes fadeIn { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: translateY(0); } }

/* Cards & Grids */
.card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 16px 18px;
  margin-bottom: 16px;
}
.card-hdr {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  margin-bottom: 12px;
}
.card-title { font-size: 15.5px; font-weight: 700; color: var(--text); }
.card-sub { font-size: 12.5px; color: var(--text-muted); margin-top: 2px; }

.grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
.grid-3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }
.grid-4 { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }

/* 3-Layer Flow */
.flow-row {
  display: grid;
  grid-template-columns: 1fr auto 1fr auto 1fr;
  gap: 10px;
  align-items: stretch;
}
.layer-node {
  background: var(--bg-elev);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 13px 15px;
  cursor: pointer;
  transition: all 0.16s ease;
  text-align: left;
}
.layer-node:hover { border-color: var(--border-hi); }
.layer-node.active {
  border-color: var(--emerald);
  background: linear-gradient(160deg, rgba(16,185,129,0.16), rgba(18,28,49,0.95));
  box-shadow: 0 0 0 1px rgba(16,185,129,0.35);
}
.layer-tag { font-size: 11px; font-weight: 700; color: var(--mint); margin-bottom: 3px; }
.layer-name { font-size: 14.5px; font-weight: 700; color: var(--text); margin-bottom: 4px; }
.layer-brief { font-size: 12px; color: var(--text-dim); }
.flow-arrow {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  color: var(--gold);
  font-size: 11px;
  font-weight: 700;
  padding: 0 4px;
  text-align: center;
}
.layer-detail {
  margin-top: 12px;
  background: var(--bg-inset);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 12px 15px;
  font-size: 13px;
  color: var(--text-dim);
}
.formula-box {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 12px;
  color: var(--cyan);
  background: rgba(15, 23, 42, 0.85);
  border: 1px solid rgba(56,189,248,0.25);
  border-radius: 6px;
  padding: 8px 10px;
  margin-top: 8px;
  overflow-x: auto;
}

/* MuJoCo Replay Player */
.player-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
  background: var(--bg-inset);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 10px 12px;
  margin-bottom: 12px;
}
.btn {
  appearance: none;
  border: 1px solid var(--border);
  background: var(--bg-elev);
  color: var(--text);
  font-family: inherit;
  font-size: 12.5px;
  font-weight: 700;
  padding: 6px 12px;
  border-radius: 7px;
  cursor: pointer;
  transition: all 0.14s;
  white-space: nowrap;
}
.btn:hover { border-color: var(--border-hi); background: #1d2d4d; }
.btn.primary { background: var(--emerald); border-color: var(--emerald); color: #052e16; }
.btn.primary:hover { background: var(--mint); }
.btn.active {
  background: var(--emerald-dim);
  border-color: var(--emerald);
  color: var(--mint);
}
.btn.amber-active {
  background: var(--amber-dim);
  border-color: var(--amber);
  color: var(--gold);
}
.btn-group { display: inline-flex; flex-wrap: wrap; gap: 5px; }

.scrub-wrap {
  flex: 1 1 240px;
  display: flex;
  align-items: center;
  gap: 10px;
}
input[type="range"] {
  -webkit-appearance: none;
  appearance: none;
  width: 100%;
  height: 6px;
  border-radius: 999px;
  background: #233452;
  outline: none;
  cursor: pointer;
}
input[type="range"]::-webkit-slider-thumb {
  -webkit-appearance: none;
  appearance: none;
  width: 16px;
  height: 16px;
  border-radius: 50%;
  background: var(--emerald);
  border: 2px solid #ecfdf5;
  box-shadow: 0 0 8px rgba(16,185,129,0.6);
  cursor: pointer;
}
input[type="range"]::-moz-range-thumb {
  width: 16px;
  height: 16px;
  border-radius: 50%;
  background: var(--emerald);
  border: 2px solid #ecfdf5;
  cursor: pointer;
}

.replay-layout {
  display: grid;
  grid-template-columns: 1.65fr 1fr;
  gap: 14px;
  align-items: stretch;
}
.canvas-box {
  background: var(--bg-inset);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 10px;
  position: relative;
}
.canvas-box canvas {
  width: 100%;
  display: block;
  border-radius: 6px;
}
.meter-stack {
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.mini-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
}
.mini-stat {
  background: var(--bg-inset);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 8px 10px;
}
.mini-stat-lbl { font-size: 11px; color: var(--text-muted); }
.mini-stat-val { font-size: 17px; font-weight: 800; color: var(--text); margin-top: 2px; }

.bellman-meter {
  background: var(--bg-inset);
  border: 1px solid var(--border);
  border-radius: 9px;
  padding: 11px 12px;
}
.bar-track {
  height: 10px;
  border-radius: 999px;
  background: #1c2942;
  overflow: hidden;
  margin-top: 4px;
}
.bar-fill { height: 100%; border-radius: 999px; transition: width 0.08s linear; }
.lap-pills {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 6px;
}
.lap-pill {
  background: var(--bg-elev);
  border: 1px solid var(--border);
  border-radius: 7px;
  padding: 6px 8px;
  font-size: 11.5px;
  cursor: pointer;
  transition: border-color 0.14s;
}
.lap-pill.current { border-color: var(--cyan); box-shadow: inset 0 0 8px rgba(56,189,248,0.18); }
.lap-pill.swap-lap { border-color: var(--amber); background: rgba(245,158,11,0.10); }

/* Sandbox (Tab 2) */
.sandbox-layout {
  display: grid;
  grid-template-columns: 380px 1fr;
  gap: 16px;
  align-items: start;
}
.ctrl-panel {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 15px;
}
.ctrl-group { margin-bottom: 14px; }
.ctrl-group:last-child { margin-bottom: 0; }
.ctrl-lbl {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 12.5px;
  font-weight: 700;
  color: var(--text-dim);
  margin-bottom: 6px;
}
.ctrl-val { color: var(--mint); font-weight: 800; font-size: 12.5px; }
.seg-btns { display: flex; flex-wrap: wrap; gap: 6px; }
.seg-btn {
  flex: 1 1 auto;
  appearance: none;
  background: var(--bg-inset);
  border: 1px solid var(--border);
  color: var(--text-dim);
  font-family: inherit;
  font-size: 12px;
  font-weight: 600;
  padding: 6px 9px;
  border-radius: 7px;
  cursor: pointer;
  text-align: center;
  transition: all 0.14s;
}
.seg-btn:hover { border-color: var(--border-hi); color: var(--text); }
.seg-btn.active {
  background: var(--emerald-dim);
  border-color: var(--emerald);
  color: var(--mint);
  font-weight: 700;
}

.sb-kpis {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 10px;
  margin-bottom: 14px;
}
.sb-kpi {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 10px 12px;
}
.sb-kpi-lbl { font-size: 11px; color: var(--text-muted); }
.sb-kpi-val { font-size: 18px; font-weight: 800; color: var(--text); margin-top: 3px; }
.sb-kpi-sub { font-size: 11px; color: var(--text-dim); margin-top: 2px; }

/* Tables */
.tbl-wrap { overflow-x: auto; border: 1px solid var(--border); border-radius: 10px; background: var(--bg-inset); }
table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
th, td { padding: 9px 11px; border-bottom: 1px solid rgba(35,52,82,0.7); text-align: right; white-space: nowrap; }
th:first-child, td:first-child, th.left, td.left { text-align: left; }
thead th {
  background: var(--bg-elev);
  color: var(--text-dim);
  font-weight: 700;
  font-size: 12px;
  position: sticky;
  top: 0;
}
tbody tr:hover { background: rgba(255,255,255,0.03); }
tbody tr.hl-row { background: rgba(16,185,129,0.08); }
tbody tr:last-child td { border-bottom: none; }

/* Callouts */
.callout {
  border-radius: 10px;
  padding: 12px 14px;
  font-size: 12.5px;
  line-height: 1.55;
  margin-top: 12px;
}
.callout-amber {
  background: rgba(245, 158, 11, 0.10);
  border: 1px solid rgba(245, 158, 11, 0.40);
  color: #fde68a;
}
.callout-emerald {
  background: rgba(16, 185, 129, 0.10);
  border: 1px solid rgba(16, 185, 129, 0.38);
  color: #a7f3d0;
}
.callout-cyan {
  background: rgba(56, 189, 248, 0.10);
  border: 1px solid rgba(56, 189, 248, 0.38);
  color: #bae6fd;
}
.callout-rose {
  background: rgba(244, 63, 94, 0.10);
  border: 1px solid rgba(244, 63, 94, 0.40);
  color: #fecdd3;
}

.tooltip-float {
  position: absolute;
  pointer-events: none;
  background: rgba(8, 13, 25, 0.94);
  border: 1px solid var(--border-hi);
  border-radius: 7px;
  padding: 6px 9px;
  font-size: 11.5px;
  color: var(--text);
  box-shadow: 0 8px 20px rgba(0,0,0,0.45);
  z-index: 20;
  display: none;
  white-space: nowrap;
}

.footer-note {
  margin-top: 22px;
  text-align: center;
  font-size: 12px;
  color: var(--text-muted);
}

@media (max-width: 1180px) {
  .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .sandbox-layout { grid-template-columns: 1fr; }
  .sb-kpis { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .replay-layout { grid-template-columns: 1fr; }
  .flow-row { grid-template-columns: 1fr; }
  .flow-arrow { transform: rotate(90deg); padding: 4px 0; }
}
@media (max-width: 780px) {
  .grid-2, .grid-3, .grid-4 { grid-template-columns: 1fr; }
  .sb-kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .kpi-grid { grid-template-columns: 1fr; }
}
</style>
</head>
<body>
<div class="shell">
  <!-- Top Hero -->
  <header class="hero">
    <div class="hero-left">
      <div class="hero-eyebrow">V5.0 RATIONAL-PILOT STRUCTURAL CLOSED-LOOP · ZERO EXTERNAL CDN</div>
      <h1>竹山毛竹无人机吊运 · V5.0 MuJoCo 物理与理性飞手三层闭环平台</h1>
      <p class="hero-sub" id="hero-subtitle"></p>
    </div>
    <div class="hero-meta" id="hero-meta-chips"></div>
  </header>

  <!-- 4 Live KPI Cards -->
  <section class="kpi-grid" id="kpi-grid"></section>

  <!-- Tab Navigation -->
  <nav class="tab-nav" role="tablist">
    <button class="tab-btn active" data-tab="tab1" role="tab">01 · 三层闭环与 MuJoCo 3D 多趟复演</button>
    <button class="tab-btn" data-tab="tab2" role="tab">02 · 理性飞手决策与选址沙盘 (实时 Bellman)</button>
    <button class="tab-btn" data-tab="tab3" role="tab">03 · Test 0 三方对账 &amp; 审稿四大检验</button>
    <button class="tab-btn" data-tab="tab4" role="tab">04 · 120 kg 未来机型反事实与林道替代</button>
  </nav>

  <!-- ================= TAB 1 ================= -->
  <section id="tab1" class="tab-panel active">
    <div class="card">
      <div class="card-hdr">
        <div>
          <div class="card-title">三层结构计量与物理闭环架构（点击任意节点查看实时参数与公式）</div>
          <div class="card-sub">物理传递单趟载荷能耗 → 飞手动态规划内生决定趟数与换电时机 → 空间选址对比全成本并划定经济服务带</div>
        </div>
        <span class="pill pill-emerald">NFXP + MaxEnt-IRL · 51态 SOC</span>
      </div>
      <div class="flow-row" id="flow-nodes">
        <button class="layer-node active" data-layer="L1" type="button">
          <div class="layer-tag">LAYER 1 · 物理引擎</div>
          <div class="layer-name">MuJoCo 3D + 降阶可微层</div>
          <div class="layer-brief">12 m 柔性吊索动力学 &amp; (m_empty + q)^1.5 诱导向动量标度 + 55% SOC 非线性压降膝点</div>
        </button>
        <div class="flow-arrow"><span>(τ_s, E_Wh)</span><span>⇄</span></div>
        <button class="layer-node" data-layer="L2" type="button">
          <div class="layer-tag">LAYER 2 · 理性飞手</div>
          <div class="layer-name">Rust (1987) / MaxEnt-IRL</div>
          <div class="layer-brief">10.66 元电池锚定人民币效用 · V(续飞) vs V(换电) 再生 Bellman 不动点</div>
        </button>
        <div class="flow-arrow"><span>E[L], C_UAV</span><span>⇄</span></div>
        <button class="layer-node" data-layer="L3" type="button">
          <div class="layer-tag">LAYER 3 · 空间选址</div>
          <div class="layer-name">无人机 vs 三轮车 / 人工</div>
          <div class="layer-brief">全成本随机效用 Logit 选址 · 内生服务带 [d_min, d_max] · 泥泞冲击外推</div>
        </button>
      </div>
      <div class="layer-detail" id="layer-detail-box"></div>
    </div>

    <!-- MuJoCo Multi-Lap Closed-Loop Replay Player -->
    <div class="card">
      <div class="card-hdr">
        <div>
          <div class="card-title" id="mj-player-title">MuJoCo 3D 多趟连续闭环实景复演</div>
          <div class="card-sub" id="mj-player-sub"></div>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;" id="mj-header-badges"></div>
      </div>

      <div class="player-toolbar">
        <button class="btn primary" id="btn-play-pause" type="button">▶ 播放</button>
        <div class="btn-group" id="speed-btns">
          <button class="btn active" data-speed="1" type="button">1x</button>
          <button class="btn" data-speed="5" type="button">5x</button>
          <button class="btn" data-speed="15" type="button">15x</button>
        </div>
        <div class="btn-group" id="lap-jump-btns"></div>
        <div class="scrub-wrap">
          <input type="range" id="mj-scrub" min="0" max="100" value="0" />
          <span class="num" style="font-size:12px;color:var(--text-dim);min-width:118px;text-align:right;" id="mj-time-readout">0.0 / 0.0 s</span>
        </div>
      </div>

      <div class="replay-layout">
        <div class="canvas-box">
          <canvas id="cv-valley" height="360"></canvas>
        </div>
        <div class="meter-stack">
          <div class="mini-grid" id="mj-live-stats"></div>
          <div class="bellman-meter" id="mj-bellman-meter"></div>
          <div class="lap-pills" id="mj-lap-pills"></div>
        </div>
      </div>

      <div class="canvas-box" style="margin-top:12px;">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;font-size:12px;color:var(--text-muted);">
          <span>同步多趟遥测条带（SOC % · 瞬时功率 kW · 吊索摆角 °）— 点击或拖拽时间轴任意位置跳转</span>
          <span class="num" id="mj-strip-phase"></span>
        </div>
        <canvas id="cv-telemetry" height="175"></canvas>
      </div>
    </div>
  </section>

  <!-- ================= TAB 2 ================= -->
  <section id="tab2" class="tab-panel">
    <div class="sandbox-layout">
      <!-- Left Controls -->
      <aside class="ctrl-panel">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
          <div>
            <div style="font-size:15px;font-weight:800;">理性飞手与选址参数台</div>
            <div style="font-size:11.5px;color:var(--text-muted);">每次拖动在浏览器内即时重解 51 态 Bellman</div>
          </div>
          <span class="pill pill-emerald num" id="sb-solve-ms">0.0 ms</span>
        </div>

        <div class="ctrl-group">
          <div class="ctrl-lbl"><span>典型场景预设</span></div>
          <div class="seg-btns" id="sb-presets">
            <button class="seg-btn active" data-preset="std25" type="button">25° 标准坡地</button>
            <button class="seg-btn" data-preset="case80505" type="button">Case80505 实景</button>
            <button class="seg-btn" data-preset="steep_far" type="button">极陡深山 (38°)</button>
            <button class="seg-btn" data-preset="mud_after_rain" type="button">雨后泥泞抢运</button>
          </div>
        </div>

        <div class="ctrl-group">
          <div class="ctrl-lbl"><span>机型平台 (Layer 1 物理映射)</span><span class="ctrl-val num" id="sb-af-cap">上限 93.4 kg</span></div>
          <div class="seg-btns" id="sb-airframe-btns">
            <button class="seg-btn active" data-af="T100S" type="button">T100S (93.4kg)</button>
            <button class="seg-btn" data-af="T100" type="button">T100 (83.4kg)</button>
            <button class="seg-btn" data-af="T70" type="button">T70 (65kg)</button>
            <button class="seg-btn" data-af="Future120" type="button">Future120 (120kg·2.8kWh)</button>
            <button class="seg-btn" data-af="Future120_215kwh" type="button">Future120 (同电池2.15kWh)</button>
          </div>
        </div>

        <div class="ctrl-group">
          <div class="ctrl-lbl"><span>计酬制度 (Layer 2 估计参数 θ)</span></div>
          <div class="seg-btns" id="sb-regime-btns">
            <button class="seg-btn active" data-regime="piece_ton" type="button">按吨计酬 (piece_ton)</button>
            <button class="seg-btn" data-regime="per_lap" type="button">按趟计酬 (per_lap)</button>
            <button class="seg-btn" data-regime="daily_wage" type="button">按天计酬 (daily_wage)</button>
          </div>
        </div>

        <div class="ctrl-group">
          <div class="ctrl-lbl"><span>天气与地面林道状态</span></div>
          <div class="seg-btns" id="sb-weather-btns">
            <button class="seg-btn active" data-weather="dry" type="button">前干今晴 (干路)</button>
            <button class="seg-btn" data-weather="wet_clear" type="button">前湿今晴 (雨后泥泞路)</button>
            <button class="seg-btn" data-weather="rain" type="button">当日降雨 (含停飞折算)</button>
          </div>
        </div>

        <div class="ctrl-group">
          <div class="ctrl-lbl"><span>水平航距 d (50–650 m)</span><span class="ctrl-val num" id="lbl-d">250 m</span></div>
          <input type="range" id="sl-d" min="50" max="650" step="5" value="250" />
        </div>
        <div class="ctrl-group">
          <div class="ctrl-lbl"><span>高差 dh (B相对A, -120..+120 m)</span><span class="ctrl-val num" id="lbl-dh">+63 m</span></div>
          <input type="range" id="sl-dh" min="-120" max="120" step="2" value="63" />
        </div>
        <div class="ctrl-group">
          <div class="ctrl-lbl"><span>山场坡度 (5–45°)</span><span class="ctrl-val num" id="lbl-slope">25°</span></div>
          <input type="range" id="sl-slope" min="5" max="45" step="1" value="25" />
        </div>
        <div class="ctrl-group">
          <div class="ctrl-lbl"><span>山场离路距 (10–400 m)</span><span class="ctrl-val num" id="lbl-road">160 m</span></div>
          <input type="range" id="sl-road" min="10" max="400" step="5" value="160" />
        </div>
        <div class="ctrl-group">
          <div class="ctrl-lbl"><span>单趟载重 (40–120 kg)</span><span class="ctrl-val num" id="lbl-payload">72.7 kg</span></div>
          <input type="range" id="sl-payload" min="40" max="120" step="0.5" value="72.7" />
        </div>
        <div class="ctrl-group">
          <div class="ctrl-lbl"><span>运价倍率 (0.6x–1.6x)</span><span class="ctrl-val num" id="lbl-rev-mult">1.00x</span></div>
          <input type="range" id="sl-rev-mult" min="0.6" max="1.6" step="0.02" value="1.0" />
        </div>
        <div class="ctrl-group">
          <div class="ctrl-lbl"><span>电池折旧+充油 C_swap (8–30 元/循环)</span><span class="ctrl-val num" id="lbl-cswap">18.66 元</span></div>
          <input type="range" id="sl-cswap" min="8" max="30" step="0.2" value="18.66" />
        </div>
      </aside>

      <!-- Right Charts & Readouts -->
      <div>
        <div class="sb-kpis" id="sb-kpi-strip"></div>
        <div id="sb-regime-alert"></div>

        <div class="grid-2" style="margin-bottom:14px;">
          <div class="card" style="margin-bottom:0;">
            <div class="card-hdr">
              <div>
                <div class="card-title">Chart A · Bellman 价值函数与换电阈值 b*</div>
                <div class="card-sub">V(续飞) vs V(换电) (左轴, 元) 与 P(续飞 | SOC) 策略曲线 (右轴)</div>
              </div>
              <span class="pill pill-amber num" id="badge-bstar">b* = 24.3%</span>
            </div>
            <div class="canvas-box">
              <canvas id="cv-bellman-policy" height="270"></canvas>
              <div class="tooltip-float" id="tt-bellman"></div>
            </div>
          </div>

          <div class="card" style="margin-bottom:0;">
            <div class="card-hdr">
              <div>
                <div class="card-title">Chart B · 1–12 趟内生概率分布 (Gauss-Hermite 推出)</div>
                <div class="card-sub">含部分堆料早停风险 h_pile 与单趟非线性压降分布</div>
              </div>
              <span class="pill pill-emerald num" id="badge-pmf-exp">E[L] = 4.44 趟</span>
            </div>
            <div class="canvas-box">
              <canvas id="cv-lap-pmf" height="270"></canvas>
            </div>
          </div>
        </div>

        <div class="card" style="margin-bottom:0;">
          <div class="card-hdr">
            <div>
              <div class="card-title">Chart C · 内生无人机成本 vs 地面搬运成本 [50–650 m] 与经济服务带</div>
              <div class="card-sub">绿色阴影区为 P(选择无人机) ≥ 50% 且单趟电量可行的内生优势带 [d_min, d_max]</div>
            </div>
            <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
              <span class="pill pill-cyan num" id="badge-band">服务带 [60, 1150] m</span>
              <span class="pill pill-slate num" id="badge-lap-phys">单趟 106s · 322Wh</span>
            </div>
          </div>
          <div class="canvas-box">
            <canvas id="cv-cost-band" height="275"></canvas>
            <div class="tooltip-float" id="tt-costband"></div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- ================= TAB 3 ================= -->
  <section id="tab3" class="tab-panel">
    <!-- Test 0 -->
    <div class="card">
      <div class="card-hdr">
        <div>
          <div class="card-title">Test 0 · 三方物理对账门禁（真实架次 ↔ MuJoCo 3D ↔ 降阶可微层）</div>
          <div class="card-sub" id="t0-sub"></div>
        </div>
        <span id="t0-status-pill"></span>
      </div>
      <div class="grid-2">
        <div>
          <div class="tbl-wrap" id="t0-edge-table"></div>
          <div id="t0-partial-note"></div>
        </div>
        <div>
          <div class="tbl-wrap" id="t0-airframe-table"></div>
          <div class="callout callout-cyan" id="t0-sign-future-box" style="margin-top:10px;"></div>
        </div>
      </div>
    </div>

    <!-- Pay Regimes -->
    <div class="card">
      <div class="card-hdr">
        <div>
          <div class="card-title">Layer 2 计酬机制结构识别对比（按吨 vs 按趟 vs 按天 vs 纯电池锚定）</div>
          <div class="card-sub">以 10.66 元/电池循环物理损耗锚定效用尺度，检验各计酬假设下的留出拟合与均衡参与约束 V(b0) ≥ 0</div>
        </div>
        <span class="pill pill-emerald">货币单位：RMB 元</span>
      </div>
      <div class="tbl-wrap" id="pay-regime-table"></div>
      <div id="theta-main-strip" style="margin-top:12px;"></div>
    </div>

    <!-- Test 1 -->
    <div class="card">
      <div class="card-hdr">
        <div>
          <div class="card-title" id="t1-title">检验 1 · 留出山场趟数/电量误差与分箱尾部偏误对比</div>
          <div class="card-sub">严格按 site_id 分组留出 20% 独立山场，比较 V5_IRL vs 黑箱 GBDT vs 纯物理 90% DOD vs 学生工程公式</div>
        </div>
        <span class="pill pill-emerald">分布 Wasserstein W1 最优</span>
      </div>
      <div class="grid-2" style="margin-bottom:12px;">
        <div class="canvas-box"><canvas id="cv-t1-bias" height="255"></canvas></div>
        <div class="canvas-box"><canvas id="cv-t1-pmf" height="255"></canvas></div>
      </div>
      <div class="tbl-wrap" id="t1-table"></div>
    </div>

    <!-- Test 2 -->
    <div class="card">
      <div class="card-hdr">
        <div>
          <div class="card-title">检验 2 · T100S → T100 / T70 跨机型零样本迁移（零重训偏好参数 θ）</div>
          <div class="card-sub">仅替换物理动力学参数 φ（动量质量标度），冻结飞手偏好 θ 预测未知机型趟数分布</div>
        </div>
        <div class="seg-btns" id="t2-af-toggle">
          <button class="seg-btn active" data-t2="T100" type="button">目标机型 T100</button>
          <button class="seg-btn" data-t2="T70" type="button">目标机型 T70</button>
        </div>
      </div>
      <div class="grid-2" style="margin-bottom:12px;">
        <div class="canvas-box"><canvas id="cv-t2-pmf" height="260"></canvas></div>
        <div class="tbl-wrap" id="t2-table"></div>
      </div>
      <div id="t2-note"></div>
    </div>

    <!-- Test 3 -->
    <div class="card">
      <div class="card-hdr">
        <div>
          <div class="card-title">检验 3 · 仅晴天训练预测雨后泥泞冲击（零雨天数据训练）</div>
          <div class="card-sub">严格仅用「前干今晴」样本校准后，外推「前湿今晴 / 前干今雨 / 前湿今雨」作业倍率、停雨恢复脉冲与运距偏移</div>
        </div>
        <span class="pill pill-amber">零雨天训练样本泄漏</span>
      </div>
      <div class="grid-2" style="margin-bottom:12px;">
        <div class="canvas-box"><canvas id="cv-t3-rates" height="255"></canvas></div>
        <div class="canvas-box"><canvas id="cv-t3-dist" height="255"></canvas></div>
      </div>
      <div class="tbl-wrap" id="t3-table"></div>
      <div class="callout callout-cyan" id="t3-tea-callout"></div>
    </div>

    <!-- Test 4 -->
    <div class="card">
      <div class="card-hdr">
        <div>
          <div class="card-title">检验 4 · 4×4 坡度 × 离路距内生服务距离带与 113,880 实飞对比</div>
          <div class="card-sub">对比模型内生服务带 [d_min, d_max] 与 T100S+T100 实飞水平距分布 [P05, P50, P95]</div>
        </div>
        <span class="pill pill-cyan">N = 113,880 实飞轨迹</span>
      </div>
      <div class="canvas-box" style="margin-bottom:12px;">
        <canvas id="cv-t4-bands" height="230"></canvas>
      </div>
      <div class="tbl-wrap" id="t4-grid-table"></div>
      <div class="callout callout-amber" id="t4-caveat-box"></div>
    </div>
  </section>

  <!-- ================= TAB 4 ================= -->
  <section id="tab4" class="tab-panel">
    <div class="card">
      <div class="card-hdr">
        <div>
          <div class="card-title">120 kg 未来重型平台（Future120）内生飞手再优化反事实</div>
          <div class="card-sub">在冻结理性飞手偏好 θ 与 10.66 元电池锚条件下，比较机型升级 + 电池扩容如何同时重塑趟数、产能与经济服务带</div>
        </div>
        <button class="btn primary" id="btn-load-f120" type="button">在沙盘中加载 Future120 (120 kg) →</button>
      </div>

      <div class="grid-4" id="cf-cards" style="margin-bottom:14px;"></div>

      <div class="grid-2" style="margin-bottom:14px;">
        <div class="canvas-box"><canvas id="cv-cf-cost" height="270"></canvas></div>
        <div class="canvas-box"><canvas id="cv-cf-band" height="270"></canvas></div>
      </div>

      <div class="tbl-wrap" id="cf-table"></div>
    </div>

    <div class="card" style="border-color:rgba(16,185,129,0.45);background:linear-gradient(135deg, rgba(16,185,129,0.10), rgba(18,28,49,0.96));">
      <div class="card-hdr">
        <div>
          <div class="card-title" style="font-size:17px;color:var(--gold);">核心政策与产业启示：空中集运让毛竹采运与修路脱钩</div>
          <div class="card-sub">基于 V5.0 三层闭环模型与 12 万+ 架次真实山区飞行实证</div>
        </div>
        <span class="pill pill-emerald">生态与经济双赢</span>
      </div>
      <div class="grid-3" id="decouple-cards"></div>
    </div>
  </section>

  <footer class="footer-note">
    V5.0 结构计量与 MuJoCo 闭环展示平台 · 数据与参数全部内嵌于本单文件 HTML5（无外部 CDN 请求） · 仅供科研与项目合作方复核验证
  </footer>
</div>

<script>
const V5_DATA = __V5_DATA_JSON__;
const MJ_DEMO = __MJ_DEMO_JSON__;

// =========================================================================
// Helpers & HiDPI Canvas Engine
// =========================================================================
const fmt = (v, d = 2) => (v === null || v === undefined || !Number.isFinite(Number(v))) ? "—" : Number(v).toFixed(d);
const fmtInt = (v) => (v === null || v === undefined || !Number.isFinite(Number(v))) ? "—" : Math.round(Number(v)).toLocaleString("en-US");
const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
const expit = (x) => 1.0 / (1.0 + Math.exp(-clamp(x, -40, 40)));
const softplus = (z) => (z > 20 ? z : Math.log1p(Math.exp(z)));

function prepCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  if (!rect || rect.width <= 10) return null;
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  const w = Math.round(rect.width);
  const h = Number(canvas.getAttribute("height")) || Math.round(rect.height) || 260;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

function drawRoundedRect(ctx, x, y, w, h, r) {
  const rad = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad);
  ctx.closePath();
}

// =========================================================================
// Exact Port of Layer 1, Layer 2 (51-State Rust 1987 Bellman), Layer 3
// =========================================================================
const SOC_GRID = Array.from({ length: 51 }, (_, i) => i * 2.0);
const GH_X = [-2.02018287, -0.95857246, 0.0, 0.95857246, 2.02018287];
const GH_W_RAW = [0.01995324, 0.39361932, 0.94530872, 0.39361932, 0.01995324];
const GH_W_SUM = GH_W_RAW.reduce((a, b) => a + b, 0);
const GH_W = GH_W_RAW.map((w) => w / GH_W_SUM);

function socDrop(eWh, socPct, nominalKwh = 2.1525) {
  const e = Math.max(eWh, 0.0);
  const b = clamp(socPct, 0.0, 100.0);
  const scale = Math.max(nominalKwh, 1e-6) / 2.1525;
  const wHi = 20.4 * scale;
  const wLo = 18.0 * scale;
  const knee = 55.0;
  const ppAbove = Math.max(b - knee, 0.0);
  const eToKnee = ppAbove * wHi;
  return e <= eToKnee ? e / wHi : ppAbove + (e - eToKnee) / wLo;
}

function predictLapPhysics(dM, dhM, slopeDeg, elevBaseM, windMs, payloadKg, phi) {
  const d = Math.max(dM, 0.0);
  const dh = dhM;
  const sl = clamp(slopeDeg, 0.0, 65.0);
  const el = elevBaseM;
  const w = clamp(windMs, 0.0, 15.0);
  const q = clamp(payloadKg, 0.0, 180.0);

  const d3d = Math.hypot(d, dh);
  const exDhp = Math.max(dh - 0.25 * d, 0.0);
  const exDhn = Math.max(-dh - 0.25 * d, 0.0);

  let tauS =
    Number(phi.tau_0) +
    Number(phi.c_d) * (d3d / 300.0) +
    Number(phi.c_dhp) * (exDhp / 100.0) +
    Number(phi.c_dhn) * (exDhn / 100.0) +
    Number(phi.c_wind) * (w / 2.0) +
    Number(phi.c_q) * ((q - 70.0) / 30.0) +
    Number(phi.c_slope) * (sl / 30.0) +
    Number(phi.c_elev) * ((el - 600.0) / 500.0);
  tauS = Math.max(tauS, 20.0);

  const mEmpty = Number(phi.empty_kg);
  const qTyp = Number(phi.q_typ_kg ?? 0.78 * Number(phi.cap_kg));
  const pHover = Number(phi.p_hover_kw);
  const pHoverRef = Number(phi.p_hover_ref_kw ?? 10.6);
  const mRefTot = Number(phi.m_ref_total_kg ?? 124.9);
  const alpha = Number(phi.power_blend_alpha ?? 0.85);

  const m15Within = Math.pow((mEmpty + q) / (mEmpty + qTyp), 1.5);
  const m15Global = Math.pow((mEmpty + q) / mRefTot, 1.5);
  let powerRatio;
  if (String(phi.model || "T100S") === "T100S") {
    powerRatio = m15Global;
  } else {
    const pPh = (pHover / pHoverRef) * m15Within;
    powerRatio = Math.pow(pPh, alpha) * Math.pow(m15Global, 1.0 - alpha);
  }

  const dhpG = Math.max(dh, 0.0);
  const dhnG = Math.max(-dh, 0.0);
  const eRoute =
    Number(phi.e_0) +
    Number(phi.e_d) * (d3d / 300.0) +
    Number(phi.e_dhp) * (dhpG / 100.0) +
    Number(phi.e_dhn) * (dhnG / 100.0) +
    Number(phi.e_wind) * (w / 2.0) +
    Number(phi.e_slope) * (sl / 30.0) +
    Number(phi.e_elev) * ((el - 600.0) / 500.0);
  const eWh = Math.max(Number(phi.e_scale_mult ?? 1.0) * powerRatio * eRoute, 20.0);
  return { tauS, eWh };
}

function solveBellman51(opts, vWarm = null) {
  return _solveBellmanImpl(opts, vWarm, true);
}

const _rem = new Float64Array(51);
const _ilo = new Int32Array(51);
const _fr = new Float64Array(51);
const _u1 = new Float64Array(51);
const _V = new Float64Array(51);
const _ghIl = new Int32Array(255);
const _ghFr = new Float64Array(255);
const _pi = new Float64Array(51);
const _piNext = new Float64Array(51);
const _socDist = new Float64Array(51);
const _pCont = new Float64Array(51);

function _solveBellmanImpl(opts, vWarm = null, fullArrays = true) {
  const {
    tauS, eWh, qKg, phi, theta, regime, cSwap, revMult = 1.0,
    bStart = 98.0, sigmaE = 0.11, rainToday = 0, engParams = V5_DATA.eng_params
  } = opts;

  const nominalKwh = Number(phi.nominal_kwh || 2.1525);
  const revParam = Number(theta.rev_param) * revMult;
  const wTime = Number(theta.w_time);
  const cElec = Number(theta.c_elec);
  const lamRisk = Number(theta.lambda_risk);
  const bSafe = Number(theta.b_safe);
  const sRisk = Math.max(Number(theta.s_risk), 0.5);
  const sigmaEps = Math.max(Number(theta.sigma_eps), 0.2);
  const invSig = 1.0 / sigmaEps;
  const hPile = clamp(Number(theta.h_pile ?? theta.p_site_end ?? 0.0022), 0.0, 0.5);
  const beta = clamp(Number(theta.beta ?? 0.95), 0.5, 0.995);
  const tauSwap = Number(theta.tau_swap_s ?? 90.0);

  let rev = 0.0;
  let u0Flow = -cSwap - wTime * (tauSwap / 3600.0);
  if (regime === "piece_ton") {
    rev = revParam * (qKg / 1000.0);
  } else if (regime === "per_lap") {
    rev = revParam;
  } else if (regime === "daily_wage") {
    rev = 0.0;
    u0Flow += revParam;
  }

  let hasUpRef = false;
  for (let s = 0; s < 51; s++) {
    const b = s * 2.0;
    const db = socDrop(eWh, b, nominalKwh);
    const r = b - db;
    _rem[s] = r;
    const bn = clamp(r, 0.0, 100.0);
    const pos = bn * 0.5;
    const lo = Math.min(49, Math.max(0, Math.floor(pos)));
    _ilo[s] = lo;
    _fr[s] = clamp(pos - lo, 0.0, 1.0);
    if (s > 0 && lo + 1 >= s) hasUpRef = true;
    const zr = clamp((bSafe - r) / sRisk, -25.0, 35.0);
    const sp = softplus(zr);
    _u1[s] = rev - wTime * (tauS / 3600.0) - cElec * (eWh / 1000.0) - lamRisk * sp * sp;
  }

  const pos0 = clamp(bStart * 0.5, 0.0, 50.0);
  const i0 = Math.min(49, Math.max(0, Math.floor(pos0)));
  const f0 = clamp(pos0 - i0, 0.0, 1.0);

  if (vWarm) {
    for (let s = 0; s < 51; s++) _V[s] = vWarm[s];
  } else {
    _V.fill(0.0);
  }

  function evalSweep(vb0) {
    const v0Val = u0Flow + beta * vb0;
    const passes = hasUpRef ? 3 : 1;
    for (let p = 0; p < passes; p++) {
      for (let k0 = 0; k0 < 4; k0++) {
        const ev0 = (1.0 - _fr[0]) * _V[_ilo[0]] + _fr[0] * _V[_ilo[0] + 1];
        const v10 = _u1[0] + beta * ev0;
        const m0 = v10 > v0Val ? v10 : v0Val;
        _V[0] = m0 + sigmaEps * Math.log(Math.exp((v10 - m0) * invSig) + Math.exp((v0Val - m0) * invSig));
      }
      for (let s = 1; s < 51; s++) {
        const lo = _ilo[s], f = _fr[s];
        const ev = (1.0 - f) * _V[lo] + f * _V[lo + 1];
        const v1s = _u1[s] + beta * ev;
        const m = v1s > v0Val ? v1s : v0Val;
        _V[s] = m + sigmaEps * Math.log(Math.exp((v1s - m) * invSig) + Math.exp((v0Val - m) * invSig));
      }
    }
    return (1.0 - f0) * _V[i0] + f0 * _V[i0 + 1];
  }

  // Exact 1D secant contraction on scalar renewal value V(b0)
  let x0 = vWarm ? ((1.0 - f0) * _V[i0] + f0 * _V[i0 + 1]) : 0.0;
  let y0 = evalSweep(x0);
  let g0 = y0 - x0;
  if (Math.abs(g0) >= 1e-7) {
    let x1 = y0;
    let y1 = evalSweep(x1);
    let g1 = y1 - x1;
    for (let it = 0; it < 10; it++) {
      if (Math.abs(g1) < 1e-7) break;
      const den = g1 - g0;
      let x2 = Math.abs(den) > 1e-12 ? x1 - (g1 * (x1 - x0)) / den : y1;
      if (!Number.isFinite(x2) || Math.abs(x2 - x1) > 400) x2 = y1;
      const y2 = evalSweep(x2);
      const g2 = y2 - x2;
      x0 = x1; g0 = g1; x1 = x2; g1 = g2;
    }
  }
  const Vb0 = (1.0 - f0) * _V[i0] + f0 * _V[i0 + 1];
  evalSweep(Vb0);

  const v0Val = u0Flow + beta * Vb0;
  let v1 = null, v0 = null, pCont = null, VOut = _V;
  if (fullArrays) {
    v1 = new Float64Array(51);
    v0 = new Float64Array(51);
    pCont = new Float64Array(51);
    VOut = new Float64Array(_V);
  }
  for (let s = 0; s < 51; s++) {
    const ev = (1.0 - _fr[s]) * _V[_ilo[s]] + _fr[s] * _V[_ilo[s] + 1];
    const v1s = _u1[s] + beta * ev;
    const pc = _rem[s] <= 0.0 ? 0.0 : expit((v1s - v0Val) * invSig);
    _pCont[s] = pc;
    if (fullArrays) {
      v1[s] = v1s;
      v0[s] = v0Val;
      pCont[s] = pc;
    }
  }

  let socStar = null;
  if (fullArrays) {
    for (let s = 0; s < 50; s++) {
      const d0 = v1[s] - v0[s];
      const d1 = v1[s + 1] - v0[s + 1];
      if ((d0 <= 0 && d1 >= 0) || (d0 >= 0 && d1 <= 0)) {
        const den = d1 - d0;
        const frac = Math.abs(den) > 1e-9 ? -d0 / den : 0.5;
        socStar = SOC_GRID[s] + frac * 2.0;
        break;
      }
    }
  }

  // 5-point Gauss-Hermite forward Markov rollout across k = 1..12
  for (let n = 0; n < 5; n++) {
    const eNode = eWh * Math.exp(sigmaE * GH_X[n]);
    for (let s = 0; s < 51; s++) {
      const dbs = socDrop(eNode, s * 2.0, nominalKwh);
      const ps = clamp(s * 2.0 - dbs, 0.0, 100.0) * 0.5;
      const il = Math.min(49, Math.max(0, Math.floor(ps)));
      _ghIl[n * 51 + s] = il;
      _ghFr[n * 51 + s] = clamp(ps - il, 0.0, 1.0);
    }
  }

  _pi.fill(0.0);
  _pi[i0] += 1.0 - f0;
  _pi[i0 + 1] += f0;
  _socDist.fill(0.0);
  const lapPmf = fullArrays ? new Float64Array(12) : null;
  let sumP = 0.0, expLapsNum = 0.0;

  for (let k = 0; k < 12; k++) {
    _piNext.fill(0.0);
    for (let s = 0; s < 51; s++) {
      const ps = _pi[s];
      if (ps <= 1e-12) continue;
      for (let n = 0; n < 5; n++) {
        const w = GH_W[n] * ps;
        const idx = n * 51 + s;
        const il = _ghIl[idx];
        const f = _ghFr[idx];
        _piNext[il] += w * (1.0 - f);
        _piNext[il + 1] += w * f;
      }
    }
    let lapMass = 0.0;
    for (let s = 0; s < 51; s++) {
      const pSurv = k === 11 ? 0.0 : (1.0 - hPile) * _pCont[s];
      const stopM = _piNext[s] * (1.0 - pSurv);
      lapMass += stopM;
      if (fullArrays) _socDist[s] += stopM;
      _pi[s] = _piNext[s] * pSurv;
    }
    if (fullArrays) lapPmf[k] = lapMass;
    sumP += lapMass;
    expLapsNum += (k + 1) * lapMass;
  }

  sumP = Math.max(sumP, 1e-12);
  const expLaps = expLapsNum / sumP;
  let expSocEnd = 0.0;
  if (fullArrays) {
    for (let k = 0; k < 12; k++) lapPmf[k] /= sumP;
    for (let s = 0; s < 51; s++) expSocEnd += (_socDist[s] / sumP) * SOC_GRID[s];
  }

  const expEnergyWh = expLaps * eWh;
  const sortieFinCost = cSwap + wTime * ((expLaps * tauS + tauSwap) / 3600.0) + cElec * (expEnergyWh / 1000.0);
  const expGrossRev = regime === "daily_wage" ? revParam : expLaps * rev;
  const expNetProfit = expGrossRev - sortieFinCost;

  // Layer 3 engineering full unit cost (matching selection_layer.compute_uav_cost)
  const expTons = Math.max(expLaps * qKg / 1000.0, 1e-5);
  const tauFlightS = expLaps * tauS + Number(engParams.sortie_overhead_s ?? 45.0);
  const tauTotalS = tauFlightS + tauSwap;
  const capScale = Number(phi.empty_kg) / 54.9;
  const airframeHourly = (Number(engParams.uav_price_yuan) / Number(engParams.uav_life_h)) * capScale;
  const downtimeMult = 1.0 / Math.max(1.0 - Number(engParams.rain_halt_prob) * rainToday, 0.15);
  const costPilot = wTime * (tauTotalS / 3600.0) * downtimeMult;
  const costAirframe = airframeHourly * (tauFlightS / 3600.0) * downtimeMult;
  const costSwap = cSwap + cElec * (expEnergyWh / 1000.0);
  const costCrew = Number(engParams.c_crew_yuan_t) * expTons;
  const cUavYuanT = (costPilot + costAirframe + costSwap + costCrew) / expTons;
  const utilizationTHr = expTons / Math.max(tauTotalS / 3600.0, 1e-5);
  const drop1 = socDrop(eWh, bStart, nominalKwh);
  const batteryFeasible = (bStart - drop1) >= Number(engParams.b_min_hard_pct ?? 8.0);

  return {
    V: VOut, v1, v0, pCont, lapPmf,
    Vb0, socStar, expLaps, expSocEnd, expEnergyWh,
    expNetProfit, cUavYuanT, utilizationTHr, batteryFeasible, drop1
  };
}

function computeGroundCost(dM, roadDistM, slopeDeg, dhM, wet, p = V5_DATA.eng_params) {
  const d = Math.max(dM, 0.0);
  const road = Math.max(roadDistM, 0.0);
  const slopeClip = clamp(slopeDeg, 0.0, Number(p.slope_clip_deg));
  const dOffroad = Math.min(road, Number(p.path_tortuosity) * d + 10.0);
  const cosSl = Math.cos((Math.min(slopeClip, 40.0) * Math.PI) / 180.0);
  const path3d = Number(p.path_tortuosity) / Math.max(cosSl, 0.6);
  const slopePen = 1.0 + Number(p.k_M) * slopeClip;

  const tanSl = Math.tan((Math.min(slopeClip, 38.0) * Math.PI) / 180.0);
  const chuteElig = dhM >= -10.0 && tanSl > Number(p.mu_chute);
  const excessTan = clamp(tanSl - Number(p.mu_chute), 0.0, 0.45);
  let chuteRelief = chuteElig ? 1.0 - 0.18 * excessTan : 1.0;
  if (dhM < -10.0) chuteRelief = 1.25;

  const wetManualMult = 1.0 + (Number(p.manual_wet_mult) - 1.0) * wet;
  const cManual = Number(p.b_M0) * dOffroad * path3d * slopePen * chuteRelief * wetManualMult;

  const dRoadEff = Math.max(Number(p.tri_road_winding) * d - dOffroad, 0.0) + Number(p.tri_base_depot_m);
  const triCycleS =
    Number(p.tri_load_s) + Number(p.tri_unload_s) +
    dRoadEff / Number(p.tri_v_loaded_ms) +
    dRoadEff / Number(p.tri_v_empty_ms);
  const triRate = Number(p.tri_daily_yuan) / (Number(p.tri_hours_day) * 3600.0);
  const triTons = Number(p.tri_cap_kg) / 1000.0;
  const wetTriMult = 1.0 + (Number(p.tri_mud_mult) - 1.0) * wet;
  const cTricycle = (triCycleS * triRate / triTons) * wetTriMult;
  return { cTotal: cManual + cTricycle, cManual, cTricycle };
}

// =========================================================================
// Hero & 4 KPI Cards Hydration
// =========================================================================
function renderHeroAndKPIs() {
  const m = V5_DATA.meta || {};
  const t0 = V5_DATA.triangle_alignment || {};
  const pr = V5_DATA.pay_regimes || {};
  const t2 = V5_DATA.test2_zeroshot_transfer || {};
  const cf = (V5_DATA.test4_distance_band_and_120kg || {}).counterfactual_120kg || {};

  document.getElementById("hero-subtitle").textContent =
    `基于 ${fmtInt(m.n_total_v2)} 架次主竹山真实飞手轨迹（全量 ${fmtInt(m.n_total_raw)}） · Rust (1987) / MaxEnt-IRL 动态离散选择 · ${fmt(m.c_bat_yuan, 2)} 元/电池循环计价锚`;

  const chips = [
    `主样本 <strong>${fmtInt(m.n_total_v2)}</strong> 架次`,
    `T100S <strong>${fmtInt(m.n_t100s)}</strong> · T100 <strong>${fmtInt(m.n_t100)}</strong> · T70 <strong>${fmtInt(m.n_t70)}</strong>`,
    `基准换电成本 <strong>${fmt(m.c_swap_yuan, 2)} 元</strong> (${fmt(m.c_bat_yuan, 2)}+${fmt(m.c_fuel_yuan, 2)})`,
    `数据时间戳 <strong>${String(m.timestamp || "").replace("T", " ").slice(0, 16)}</strong>`,
  ];
  document.getElementById("hero-meta-chips").innerHTML = chips.map((c) => `<div class="chip">${c}</div>`).join("");

  const mjRo = t0.mujoco_vs_reduced_order || {};
  const tauMd = (mjRo.tau_s || {}).mdape_pct;
  const eMd = (mjRo.e_wh || {}).mdape_pct;
  const t0Status = String(t0.status || "PARTIAL");
  const t0PillCls = t0Status === "PASSED" ? "pill-emerald" : "pill-amber";

  const pTon = pr.piece_ton || {};
  const pDaily = pr.daily_wage || {};
  const revTon = (pTon.theta || {}).rev_param;

  const t2T100 = t2.T100 || {};
  const obsMean = (t2T100.Observed || {}).mean_laps;
  const v5T100 = t2T100.V5_IRL_physics_swap || {};
  const gbT100 = t2T100.BlackBox_GBDT_T100S || {};

  const b72 = cf.T100S_baseline_72kg || cf.T100S || {};
  const f120 = cf.Future120 || {};
  const dropPct = b72.c_uav_yuan_t ? ((b72.c_uav_yuan_t - f120.c_uav_yuan_t) / b72.c_uav_yuan_t) * 100.0 : 0.0;

  const kpis = [
    {
      cls: "",
      title: "1 · 样本底座与三方物理对账",
      pill: `<span class="pill ${t0PillCls}">Test 0: ${t0Status}</span>`,
      val: `${fmtInt(m.n_total_v2)} 架次`,
      desc: `MuJoCo ↔ 降阶层 (${t0.n_rows_total || 52}网格)：时长 MdAPE <strong>${fmt(tauMd, 2)}%</strong>，电耗 MdAPE <strong>${fmt(eMd, 2)}%</strong>；如实披露 SOC 降幅边为 PARTIAL。`,
    },
    {
      cls: "amber",
      title: "2 · 货币单位锚与计酬机制识别",
      pill: `<span class="pill pill-emerald">按吨 IR 满足</span>`,
      val: `${fmt(revTon, 1)} 元/吨`,
      desc: `10.66 元/循环锚定下，按吨均衡 V(b0)=<strong>+${fmt(pTon.mean_V_bstart_yuan, 1)} 元</strong>；按天制 V(b0)=<strong style="color:#fda4af">${fmt(pDaily.mean_V_bstart_yuan, 1)} 元</strong> 违反参与约束。`,
    },
    {
      cls: "cyan",
      title: "3 · 零样本迁移 (T100S → T100)",
      pill: `<span class="pill pill-cyan">零重训 θ</span>`,
      val: `${fmt(v5T100.mean_laps, 2)} vs ${fmt(obsMean, 2)} 趟`,
      desc: `V5 精确复现 T100 减趟分布 (W1=<strong>${fmt(v5T100.wasserstein_laps, 3)}</strong>)；黑箱 GBDT 漂移失真至 <strong>${fmt(gbT100.mean_laps, 2)} 趟</strong> (W1=${fmt(gbT100.wasserstein_laps, 3)})。`,
    },
    {
      cls: "mint",
      title: "4 · Future120 (120 kg) 跃迁",
      pill: `<span class="pill pill-emerald">成本 ↓${fmt(dropPct, 1)}%</span>`,
      val: `${fmt(f120.c_uav_yuan_t, 1)} 元/吨`,
      desc: `较 T100S 实飞 (${fmt(b72.c_uav_yuan_t, 1)} 元/t) 产能升至 <strong>${fmt(f120.utilization_t_hr, 2)} t/h</strong>；服务带由 [${fmt(b72.d_min, 0)}, ${fmt(b72.d_max, 0)}] m 扩至 <strong>[${fmt(f120.d_min, 0)}, ${fmt(f120.d_max, 0)}] m</strong>。`,
    },
  ];

  document.getElementById("kpi-grid").innerHTML = kpis
    .map(
      (k) => `
      <div class="kpi-card ${k.cls}">
        <div class="kpi-top"><span class="kpi-title">${k.title}</span>${k.pill}</div>
        <div class="kpi-val num">${k.val}</div>
        <div class="kpi-desc">${k.desc}</div>
      </div>`
    )
    .join("");
}

// =========================================================================
// TAB 1: Interactive 3-Layer Flow + MuJoCo Closed-Loop Replay Player
// =========================================================================
function initLayerFlow() {
  const th = V5_DATA.theta_main || {};
  const phiT100s = (V5_DATA.phi_models || {}).T100S || {};
  const eng = V5_DATA.eng_params || {};
  const details = {
    L1: {
      title: "Layer 1：MuJoCo 3D 柔性吊索物理引擎 ⇄ 降阶可微飞行层",
      body: `以真实 FABDEM 地形与 12 m 10 连杆柔性吊索仿真为锚，构建无负约束可微单趟模型 (T100S 拟合 N=${fmtInt(phiT100s.n_tau_train)} 趟)。跨机型通过动量理论质量标度 ((m_empty + q)^1.5) 零标签迁移，并结合 55% SOC 压降膝点 (20.4 → 18.0 Wh/pp) 刻画锂电池末段电压跌落。`,
      formula: `τ_s = ${fmt(phiT100s.tau_0, 1)} + ${fmt(phiT100s.c_d, 1)}·(d3d/300) + ${fmt(phiT100s.c_dhp, 1)}·(ex_dh+/100) + ${fmt(phiT100s.c_dhn, 1)}·(ex_dh-/100) + ${fmt(phiT100s.c_q, 2)}·((q-70)/30)  |  E_Wh ∝ ((m_empty+q)/124.9)^1.5`,
    },
    L2: {
      title: "Layer 2：Rust (1987) / MaxEnt-IRL 51 态理性飞手动态离散选择",
      body: `飞手在每趟返航起落点观测当前 SOC b ∈ {0,2,…,100}%，比较「再续飞一趟」V1(b) 与「立即降落换电再生」V0(b)。10.66 元/循环电池磨损 + 8.00 元野外油机发电构成硬性货币锚，直接识别出时间机会成本 w_time = ${fmt(th.w_time, 2)} 元/h、计件运价 rev = ${fmt(th.rev_param, 2)} 元/吨与低电惩罚拐点 b_safe = ${fmt(th.b_safe, 2)}%。`,
      formula: `u1(b) = rev(q) - ${fmt(th.w_time, 1)}·(τ/3600) - ${fmt(th.c_elec, 2)}·(E/1000) - ${fmt(th.lambda_risk, 2)}·softplus((${fmt(th.b_safe, 1)} - b')/${fmt(th.s_risk, 1)})²  |  u0 = -${fmt(th.c_swap, 2)} - w_time·(90/3600) + 0.95·V(98%)`,
    },
    L3: {
      title: "Layer 3：内生无人机成本 vs 地面人工/三轮车空间选址与距离带",
      body: `将 Layer 2 解出的内生期望趟数 E[L]、总工时与能耗代入全成本核算 (含飞手机手时薪、折旧、换电与 15 元/t 地勤)，与工程地面成本 C_ground(人工挑运/溜竹 + 盘山三轮车) 进行随机效用 Logit 选址 (γ=${fmt(eng.gamma, 4)}, 校准 b_M0=${fmt(eng.b_M0, 4)})，内生推导出经济优势区间 [d_min, d_max]。`,
      formula: `P(UAV | z, wet) = sigmoid(γ · (C_ground - C_UAV)) · 1[b_start - Δb_1 ≥ 8%]  |  泥泞冲击：人工 ×${fmt(eng.manual_wet_mult, 2)}, 三轮车 ×${fmt(eng.tri_mud_mult, 1)}, 降雨停飞 ${fmt(eng.rain_halt_prob * 100, 0)}%`,
    },
  };
  const box = document.getElementById("layer-detail-box");
  const nodes = document.querySelectorAll("#flow-nodes .layer-node");
  function show(k) {
    nodes.forEach((n) => n.classList.toggle("active", n.dataset.layer === k));
    const d = details[k];
    box.innerHTML = `<div style="font-weight:700;color:var(--text);margin-bottom:4px;">${d.title}</div><div>${d.body}</div><div class="formula-box">${d.formula}</div>`;
  }
  nodes.forEach((n) => n.addEventListener("click", () => show(n.dataset.layer)));
  show("L1");
}

const PHASE_MAP = {
  ARMING: { cn: "A点待命自检", color: "#94a3b8" },
  TAKEOFF_A: { cn: "A点空载起飞", color: "#38bdf8" },
  CRUISE_TO_B: { cn: "空载飞赴B点", color: "#38bdf8" },
  DESCEND_HOOK_B: { cn: "B点悬停挂钩", color: "#fbbf24" },
  LIFT_OFF_B: { cn: "重载离地拉起", color: "#f59e0b" },
  CLIMB_CRUISE_TO_A: { cn: "重载爬升返航", color: "#10b981" },
  SETTLE_RELEASE_A: { cn: "A点稳摆卸货", color: "#34d399" },
  RECLIMB_A: { cn: "A点拉起续飞", color: "#60a5fa" },
  LAND_A: { cn: "A点着陆停机", color: "#fbbf24" },
  SWAP_BATTERY: { cn: "90s 触发换电 SWAP", color: "#f43f5e" },
};

const mjState = {
  idx: 0,
  playing: false,
  speed: 1,
  lastTs: 0,
  simAccum: 0,
};

function initMjPlayer() {
  const tel = MJ_DEMO.telemetry || [];
  const laps = MJ_DEMO.laps_summary || [];
  const terrain = MJ_DEMO.terrain || {};
  const dM = laps.length ? laps[0].d_m : Math.abs((terrain.pad_B || [255])[0] - (terrain.pad_A || [0])[0]);
  const dhM = laps.length ? laps[0].dh_m : (terrain.pad_B || [0, 0, 74])[2] - (terrain.pad_A || [0, 0, 124])[2];
  const qKg = laps.length ? laps[0].payload_kg : 70.4;

  document.getElementById("mj-player-title").textContent =
    `MuJoCo 3D 多趟连续闭环实景复演 · ${MJ_DEMO.airframe} (${MJ_DEMO.n_laps_completed} 趟连续 + 换电)`;
  document.getElementById("mj-player-sub").textContent =
    `场景 ${MJ_DEMO.scene_id} · 航距 ${fmt(dM, 1)} m · 高差 ${fmt(dhM, 1)} m · 单趟载重 ${fmt(qKg, 1)} kg · 数据源 ${MJ_DEMO.source_filename}`;

  document.getElementById("mj-header-badges").innerHTML = [
    `<span class="pill pill-emerald">连续完成 ${MJ_DEMO.n_laps_completed} 趟</span>`,
    `<span class="pill pill-cyan">SOC ${fmt(MJ_DEMO.start_soc_pct, 1)}% → ${fmt(MJ_DEMO.end_soc_pct, 1)}%</span>`,
    `<span class="pill pill-amber">累计净利润 +${fmt(MJ_DEMO.cum_profit_yuan, 2)} 元</span>`,
  ].join("");

  const scrub = document.getElementById("mj-scrub");
  scrub.max = Math.max(0, tel.length - 1);

  // Build Lap Jump buttons
  const jumpWrap = document.getElementById("lap-jump-btns");
  const lapStartIdx = {};
  let swapIdx = -1;
  for (let i = 0; i < tel.length; i++) {
    const lp = tel[i].lap;
    if (lapStartIdx[lp] === undefined) lapStartIdx[lp] = i;
    if (tel[i].phase === "SWAP_BATTERY" && swapIdx < 0) swapIdx = i;
  }
  const jumpBtns = [];
  for (let k = 1; k <= MJ_DEMO.n_laps_completed; k++) {
    if (lapStartIdx[k] !== undefined) {
      jumpBtns.push(`<button class="btn" data-jump="${lapStartIdx[k]}" type="button">第${k}趟</button>`);
    }
  }
  if (swapIdx >= 0) {
    jumpBtns.push(`<button class="btn amber-active" data-jump="${swapIdx}" type="button">换电 SWAP</button>`);
  }
  jumpWrap.innerHTML = jumpBtns.join("");
  jumpWrap.querySelectorAll("button").forEach((b) => {
    b.addEventListener("click", () => {
      mjState.idx = Number(b.dataset.jump);
      mjState.playing = false;
      syncPlayBtn();
      renderMjFrame();
    });
  });

  // Render Lap Pills
  const pillsHtml = laps
    .map((lp) => {
      const isSwap = lp.action_after_lap === "swap";
      const startI = lapStartIdx[lp.lap] ?? 0;
      return `
        <div class="lap-pill ${isSwap ? "swap-lap" : ""}" data-lap="${lp.lap}" data-jump="${startI}">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:2px;">
            <strong style="color:${isSwap ? "var(--gold)" : "var(--text)"}">第 ${lp.lap} 趟</strong>
            <span class="pill ${isSwap ? "pill-rose" : "pill-emerald"}" style="font-size:10px;padding:1px 6px;">${isSwap ? "触发换电" : "继续续飞"}</span>
          </div>
          <div class="num" style="color:var(--text-dim);">耗时 ${fmt(lp.lap_time_s, 1)}s · ${fmt(lp.lap_energy_wh, 0)}Wh · 余电 ${fmt(lp.soc_end_pct, 1)}%</div>
          <div class="num" style="color:var(--text-muted);font-size:10.5px;">V续 ${fmt(lp.v_cont, 1)} vs V换 ${fmt(lp.v_swap, 1)} · P续 ${fmt(lp.p_cont * 100, 1)}%</div>
        </div>`;
    })
    .join("");
  document.getElementById("mj-lap-pills").innerHTML = pillsHtml;
  document.querySelectorAll("#mj-lap-pills .lap-pill").forEach((el) => {
    el.addEventListener("click", () => {
      mjState.idx = Number(el.dataset.jump);
      renderMjFrame();
    });
  });

  // Playback controls
  function syncPlayBtn() {
    document.getElementById("btn-play-pause").textContent = mjState.playing ? "⏸ 暂停" : "▶ 播放";
  }
  document.getElementById("btn-play-pause").addEventListener("click", () => {
    mjState.playing = !mjState.playing;
    if (mjState.playing && mjState.idx >= tel.length - 1) mjState.idx = 0;
    mjState.lastTs = performance.now();
    syncPlayBtn();
  });
  document.querySelectorAll("#speed-btns button").forEach((b) => {
    b.addEventListener("click", () => {
      mjState.speed = Number(b.dataset.speed);
      document.querySelectorAll("#speed-btns button").forEach((x) => x.classList.toggle("active", x === b));
    });
  });
  scrub.addEventListener("input", () => {
    mjState.idx = Number(scrub.value);
    renderMjFrame();
  });

  // Click / drag on telemetry strip to scrub
  const cvTel = document.getElementById("cv-telemetry");
  let draggingTel = false;
  function scrubFromEvt(e) {
    const rect = cvTel.getBoundingClientRect();
    const padL = 46, padR = 16;
    const u = clamp((e.clientX - rect.left - padL) / Math.max(rect.width - padL - padR, 10), 0, 1);
    mjState.idx = Math.round(u * Math.max(0, tel.length - 1));
    renderMjFrame();
  }
  cvTel.addEventListener("mousedown", (e) => { draggingTel = true; scrubFromEvt(e); });
  window.addEventListener("mousemove", (e) => { if (draggingTel) scrubFromEvt(e); });
  window.addEventListener("mouseup", () => { draggingTel = false; });

  function tick(ts) {
    if (mjState.playing && tel.length > 1) {
      const dt = Math.min((ts - mjState.lastTs) / 1000.0, 0.12);
      mjState.lastTs = ts;
      const curT = tel[mjState.idx].t_s;
      const targetT = curT + dt * mjState.speed;
      while (mjState.idx < tel.length - 1 && tel[mjState.idx + 1].t_s <= targetT) {
        mjState.idx++;
      }
      if (mjState.idx >= tel.length - 1) {
        mjState.playing = false;
        syncPlayBtn();
      }
      if (document.getElementById("tab1").classList.contains("active")) {
        renderMjFrame();
      }
    } else {
      mjState.lastTs = ts;
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
  renderMjFrame();
}

function renderMjFrame() {
  const tel = MJ_DEMO.telemetry || [];
  if (!tel.length) return;
  const idx = clamp(mjState.idx, 0, tel.length - 1);
  const pt = tel[idx];
  const totalT = tel[tel.length - 1].t_s;

  document.getElementById("mj-scrub").value = idx;
  document.getElementById("mj-time-readout").textContent = `${fmt(pt.t_s, 1)} / ${fmt(totalT, 1)} s`;

  const phInfo = PHASE_MAP[pt.phase] || { cn: pt.phase, color: "#cbd5e1" };
  document.getElementById("mj-strip-phase").innerHTML =
    `第 ${pt.lap} 趟 · <strong style="color:${phInfo.color}">${phInfo.cn}</strong>`;

  // Live stats cards
  const liveStats = [
    ["当前趟数 / 状态", `第 ${pt.lap} / ${MJ_DEMO.n_laps_completed} 趟`, phInfo.cn, phInfo.color],
    ["实时电池 SOC", `${fmt(pt.soc_pct, 1)} %`, pt.phase === "SWAP_BATTERY" ? "已换满电电池" : `起始 ${fmt(MJ_DEMO.start_soc_pct, 0)}%`, pt.soc_pct < 36 ? "#f43f5e" : "#34d399"],
    ["瞬时功率 / 累计电耗", `${fmt(pt.power_kw, 1)} kW`, `累计 ${fmt(pt.energy_wh, 0)} Wh`, "#38bdf8"],
    ["吊索摆角 / 累计净利", `${fmt(pt.swing_deg, 1)}°`, `${pt.cum_profit_yuan >= 0 ? "+" : ""}${fmt(pt.cum_profit_yuan, 2)} 元`, "#fbbf24"],
  ];
  document.getElementById("mj-live-stats").innerHTML = liveStats
    .map(
      ([lbl, val, sub, col]) => `
      <div class="mini-stat">
        <div class="mini-stat-lbl">${lbl}</div>
        <div class="mini-stat-val num" style="color:${col}">${val}</div>
        <div class="num" style="font-size:11px;color:var(--text-muted);">${sub}</div>
      </div>`
    )
    .join("");

  // Bellman Decision Meter
  const vMax = Math.max(10.0, Math.abs(pt.v_cont), Math.abs(pt.v_swap), 80.0);
  const wCont = clamp((pt.v_cont / vMax) * 100, 0, 100);
  const wSwap = clamp((pt.v_swap / vMax) * 100, 0, 100);
  const pPct = clamp(pt.p_cont * 100, 0, 100);
  const isSwapNow = pt.phase === "SWAP_BATTERY" || (pt.v_cont < pt.v_swap && pt.p_cont < 0.5);

  document.getElementById("mj-bellman-meter").innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
      <strong style="font-size:12.5px;">Rust (1987) Bellman 决策表</strong>
      <span class="pill ${isSwapNow ? "pill-rose" : "pill-emerald"}">${isSwapNow ? "触发换电 SWAP" : "决策：继续续飞"}</span>
    </div>
    <div style="margin-bottom:7px;">
      <div style="display:flex;justify-content:space-between;font-size:11.5px;">
        <span style="color:var(--mint);">V(续飞)</span>
        <span class="num" style="font-weight:700;color:var(--mint);">${fmt(pt.v_cont, 2)} 元</span>
      </div>
      <div class="bar-track"><div class="bar-fill" style="width:${wCont}%;background:var(--emerald);"></div></div>
    </div>
    <div style="margin-bottom:8px;">
      <div style="display:flex;justify-content:space-between;font-size:11.5px;">
        <span style="color:var(--gold);">V(换电)</span>
        <span class="num" style="font-weight:700;color:var(--gold);">${fmt(pt.v_swap, 2)} 元</span>
      </div>
      <div class="bar-track"><div class="bar-fill" style="width:${wSwap}%;background:var(--amber);"></div></div>
    </div>
    <div>
      <div style="display:flex;justify-content:space-between;font-size:11.5px;">
        <span style="color:var(--cyan);">续飞条件概率 P(续飞 | SOC)</span>
        <span class="num" style="font-weight:700;color:${pPct < 50 ? "#fda4af" : "var(--cyan)"};">${fmt(pPct, 1)}%</span>
      </div>
      <div class="bar-track" style="position:relative;">
        <div class="bar-fill" style="width:${pPct}%;background:${pPct < 50 ? "var(--rose)" : "var(--cyan)"};"></div>
        <div style="position:absolute;left:50%;top:0;bottom:0;width:2px;background:#f8fafc;"></div>
      </div>
    </div>`;

  // Highlight active lap pill
  document.querySelectorAll("#mj-lap-pills .lap-pill").forEach((el) => {
    el.classList.toggle("current", Number(el.dataset.lap) === pt.lap);
  });

  drawValleyCanvas(idx);
  drawTelemetryStrip(idx);
}

function drawValleyCanvas(idx) {
  const cv = document.getElementById("cv-valley");
  const info = prepCanvas(cv);
  if (!info) return;
  const { ctx, w, h } = info;
  const tel = MJ_DEMO.telemetry;
  const pt = tel[idx];
  const terrain = MJ_DEMO.terrain || {};
  const prof = terrain.profile || [[0, 124.5], [255, 74.1]];
  const padA = terrain.pad_A || [0, 0, 124.5];
  const padB = terrain.pad_B || [255.1, 0, 74.1];
  const completedCount = pt.phase === "SWAP_BATTERY"
    ? MJ_DEMO.n_laps_completed
    : Math.max(0, pt.lap - 1 + (pt.phase === "SETTLE_RELEASE_A" || pt.phase === "RECLIMB_A" || pt.phase === "LAND_A" ? 1 : 0));

  const xMin = Math.min(padA[0], padB[0]) - 30;
  const xMax = Math.max(padA[0], padB[0]) + 32;
  let zMin = Math.min(...prof.map((p) => p[1]), padB[2]) - 12;
  let zMax = Math.max(...prof.map((p) => p[1]), padA[2]) + 42;
  for (let i = 0; i < tel.length; i += 4) {
    if (tel[i].uav_pos[2] + 16 > zMax) zMax = tel[i].uav_pos[2] + 16;
  }

  const mL = 48, mR = 20, mT = 36, mB = 34;
  const pw = w - mL - mR, ph = h - mT - mB;
  const mx = (x) => mL + ((x - xMin) / (xMax - xMin)) * pw;
  const mz = (z) => mT + ph - ((z - zMin) / (zMax - zMin)) * ph;

  // Sky gradient
  const sky = ctx.createLinearGradient(0, 0, 0, h);
  sky.addColorStop(0, "#0b1426");
  sky.addColorStop(0.65, "#101e36");
  sky.addColorStop(1, "#0b1322");
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, w, h);

  // Grid lines
  ctx.strokeStyle = "rgba(51, 65, 85, 0.35)";
  ctx.lineWidth = 1;
  ctx.font = "11px system-ui, sans-serif";
  ctx.fillStyle = "#94a3b8";
  for (let x = 0; x <= 260; x += 50) {
    const px = mx(x);
    ctx.beginPath(); ctx.moveTo(px, mT); ctx.lineTo(px, mT + ph); ctx.stroke();
    ctx.textAlign = "center";
    ctx.fillText(`${x}m`, px, h - 12);
  }
  for (let z = Math.ceil(zMin / 20) * 20; z <= zMax; z += 20) {
    const pz = mz(z);
    ctx.beginPath(); ctx.moveTo(mL, pz); ctx.lineTo(w - mR, pz); ctx.stroke();
    ctx.textAlign = "right";
    ctx.fillText(`${z}m`, mL - 6, pz + 4);
  }

  // Real DEM terrain polygon
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(mx(prof[0][0]), mT + ph);
  for (const [x, z] of prof) ctx.lineTo(mx(x), mz(z));
  ctx.lineTo(mx(prof[prof.length - 1][0]), mT + ph);
  ctx.closePath();
  const terrGrad = ctx.createLinearGradient(0, mz(zMax - 20), 0, mT + ph);
  terrGrad.addColorStop(0, "rgba(16, 185, 129, 0.32)");
  terrGrad.addColorStop(0.5, "rgba(15, 76, 58, 0.45)");
  terrGrad.addColorStop(1, "rgba(8, 25, 22, 0.85)");
  ctx.fillStyle = terrGrad;
  ctx.fill();

  // Terrain ridge line
  ctx.beginPath();
  prof.forEach(([x, z], k) => (k === 0 ? ctx.moveTo(mx(x), mz(z)) : ctx.lineTo(mx(x), mz(z))));
  ctx.strokeStyle = "#10b981";
  ctx.lineWidth = 2.2;
  ctx.stroke();

  // Subtle bamboo tufts along hillside
  ctx.strokeStyle = "rgba(52, 211, 153, 0.32)";
  ctx.lineWidth = 1.4;
  for (let i = 3; i < prof.length - 3; i += 4) {
    const [bx, bz] = prof[i];
    if (Math.abs(bx - padA[0]) < 14 || Math.abs(bx - padB[0]) < 14) continue;
    const px = mx(bx), pz = mz(bz);
    ctx.beginPath();
    ctx.moveTo(px, pz); ctx.lineTo(px - 3, pz - 11);
    ctx.moveTo(px, pz); ctx.lineTo(px + 2, pz - 13);
    ctx.stroke();
  }
  ctx.restore();

  // Pad A (concrete H-pad) & Pad B (logging clearing)
  const ax = mx(padA[0]), az = mz(padA[2]);
  ctx.fillStyle = "#475569";
  ctx.fillRect(ax - 18, az - 4, 36, 6);
  ctx.fillStyle = "#f59e0b";
  ctx.fillRect(ax - 12, az - 4, 24, 2);
  ctx.fillStyle = "#e2e8f0";
  ctx.font = "bold 11px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(`Pad A 集散坪 (已返 ${completedCount} 趟)`, ax, az + 17);
  if (completedCount > 0) {
    for (let st = 0; st < Math.min(completedCount, 6); st++) {
      ctx.fillStyle = "#84cc16";
      ctx.fillRect(ax - 15 + (st % 2) * 14, az - 8 - Math.floor(st / 2) * 4, 12, 3);
    }
  }

  const bx = mx(padB[0]), bz = mz(padB[2]);
  ctx.fillStyle = "#78350f";
  ctx.fillRect(bx - 16, bz - 4, 32, 6);
  // Waiting bamboo bundle icon at B when not loaded
  if (!pt.is_loaded && Math.abs(pt.bundle_pos[0] - padB[0]) < 25) {
    ctx.fillStyle = "#84cc16";
    ctx.fillRect(mx(pt.bundle_pos[0]) - 9, mz(pt.bundle_pos[2]) - 4, 18, 7);
  }
  ctx.fillStyle = "#fde68a";
  ctx.fillText("Pad B 山场采伐区", bx, bz + 17);

  // Recent flight path breadcrumbs
  const tailStart = Math.max(0, idx - 65);
  for (let i = tailStart + 1; i <= idx; i++) {
    const p0 = tel[i - 1], p1 = tel[i];
    const alpha = 0.12 + 0.65 * ((i - tailStart) / Math.max(1, idx - tailStart));
    ctx.strokeStyle = p1.is_loaded ? `rgba(245, 158, 11, ${alpha})` : `rgba(56, 189, 248, ${alpha})`;
    ctx.lineWidth = p1.is_loaded ? 2.4 : 1.6;
    ctx.beginPath();
    ctx.moveTo(mx(p0.uav_pos[0]), mz(p0.uav_pos[2]));
    ctx.lineTo(mx(p1.uav_pos[0]), mz(p1.uav_pos[2]));
    ctx.stroke();
  }

  // 12 m flexible sling: uav -> hook -> bundle
  const ux = mx(pt.uav_pos[0]), uz = mz(pt.uav_pos[2]);
  const hx = mx(pt.hook_pos[0]), hz = mz(pt.hook_pos[2]);
  const lbx = mx(pt.bundle_pos[0]), lbz = mz(pt.bundle_pos[2]);

  if (pt.phase !== "SWAP_BATTERY") {
    ctx.strokeStyle = pt.is_loaded ? "#fbbf24" : "#94a3b8";
    ctx.lineWidth = pt.is_loaded ? 2.2 : 1.5;
    ctx.beginPath();
    ctx.moveTo(ux, uz + 3);
    const ctrlX = (ux + hx) * 0.5 + (pt.is_loaded ? 0 : 3);
    const ctrlZ = (uz + hz) * 0.5;
    ctx.quadraticCurveTo(ctrlX, ctrlZ, hx, hz);
    ctx.stroke();

    // Hook dot
    ctx.fillStyle = "#e2e8f0";
    ctx.beginPath();
    ctx.arc(hx, hz, 3, 0, Math.PI * 2);
    ctx.fill();

    // Bundle attached if loaded
    if (pt.is_loaded) {
      ctx.strokeStyle = "#fbbf24";
      ctx.beginPath(); ctx.moveTo(hx, hz); ctx.lineTo(lbx, lbz); ctx.stroke();
      ctx.save();
      ctx.translate(lbx, lbz);
      ctx.fillStyle = "#65a30d";
      ctx.strokeStyle = "#ecfccb";
      ctx.lineWidth = 1.2;
      drawRoundedRect(ctx, -12, -5, 24, 10, 3);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }
  }

  // Animated UAV silhouette
  const prevP = tel[Math.max(0, idx - 1)];
  const vx = pt.uav_pos[0] - prevP.uav_pos[0];
  const tilt = clamp(vx * 0.045, -0.22, 0.22);
  ctx.save();
  ctx.translate(ux, uz);
  ctx.rotate(tilt);
  // Arms & body
  ctx.fillStyle = "#0f172a";
  ctx.strokeStyle = pt.phase === "SWAP_BATTERY" ? "#f43f5e" : "#34d399";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(-16, 0); ctx.lineTo(16, 0);
  ctx.stroke();
  drawRoundedRect(ctx, -9, -4, 18, 8, 3);
  ctx.fill();
  ctx.stroke();
  // Spinning rotor blades
  const spin = (idx % 2 === 0) ? 11 : 7;
  ctx.strokeStyle = "rgba(226, 232, 240, 0.85)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(-16 - spin, -5); ctx.lineTo(-16 + spin, -5);
  ctx.moveTo(16 - spin, -5); ctx.lineTo(16 + spin, -5);
  ctx.stroke();
  ctx.restore();

  // Top-left phase badge + top-right swing/SOC HUD
  const phInfo = PHASE_MAP[pt.phase] || { cn: pt.phase, color: "#e2e8f0" };
  ctx.fillStyle = "rgba(8, 13, 25, 0.85)";
  ctx.strokeStyle = phInfo.color;
  ctx.lineWidth = 1.2;
  drawRoundedRect(ctx, 12, 10, 210, 26, 6);
  ctx.fill(); ctx.stroke();
  ctx.fillStyle = phInfo.color;
  ctx.font = "bold 12px system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(`第 ${pt.lap} 趟 · ${phInfo.cn}`, 22, 27);

  ctx.fillStyle = "rgba(8, 13, 25, 0.85)";
  ctx.strokeStyle = "rgba(51, 65, 85, 0.8)";
  drawRoundedRect(ctx, w - 235, 10, 223, 26, 6);
  ctx.fill(); ctx.stroke();
  ctx.fillStyle = "#e2e8f0";
  ctx.textAlign = "right";
  ctx.fillText(`摆角 ${fmt(pt.swing_deg, 1)}°  |  ${pt.is_loaded ? "重载 70.4kg" : "空载"}`, w - 20, 27);

  if (pt.phase === "SWAP_BATTERY") {
    ctx.fillStyle = "rgba(244, 63, 94, 0.16)";
    ctx.strokeStyle = "#f43f5e";
    ctx.lineWidth = 1.6;
    drawRoundedRect(ctx, w / 2 - 175, 44, 350, 34, 8);
    ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#fecdd3";
    ctx.font = "bold 12.5px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(`V(续飞) < V(换电) · 理性触发 90s 换电 (-${fmt(MJ_DEMO.c_swap_yuan, 2)} 元)`, w / 2, 65);
  }
}

function drawTelemetryStrip(idx) {
  const cv = document.getElementById("cv-telemetry");
  const info = prepCanvas(cv);
  if (!info) return;
  const { ctx, w, h } = info;
  const tel = MJ_DEMO.telemetry;
  if (!tel.length) return;

  const tMax = Math.max(tel[tel.length - 1].t_s, 1);
  const pL = 46, pR = 16, pT = 14, pB = 24;
  const pw = w - pL - pR, ph = h - pT - pB;
  const mx = (t) => pL + (t / tMax) * pw;

  ctx.fillStyle = "#090f1d";
  ctx.fillRect(0, 0, w, h);

  // Shade SWAP_BATTERY / Lap dividers
  let lastLap = tel[0].lap;
  for (let i = 1; i < tel.length; i++) {
    if (tel[i].lap !== lastLap) {
      const lx = mx(tel[i].t_s);
      ctx.strokeStyle = "rgba(148,163,184,0.28)";
      ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(lx, pT); ctx.lineTo(lx, pT + ph); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#94a3b8";
      ctx.font = "10.5px system-ui, sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(`L${tel[i].lap}`, lx + 3, pT + 10);
      lastLap = tel[i].lap;
    }
    if (tel[i].phase === "SWAP_BATTERY") {
      const sx0 = mx(tel[i - 1].t_s), sx1 = mx(tel[i].t_s);
      ctx.fillStyle = "rgba(244, 63, 94, 0.16)";
      ctx.fillRect(sx0, pT, Math.max(4, sx1 - sx0), ph);
    }
  }

  // Horizontal axis ticks
  ctx.strokeStyle = "rgba(51,65,85,0.35)";
  ctx.lineWidth = 1;
  for (let k = 0; k <= 4; k++) {
    const gy = pT + (k / 4) * ph;
    ctx.beginPath(); ctx.moveTo(pL, gy); ctx.lineTo(w - pR, gy); ctx.stroke();
  }
  ctx.fillStyle = "#94a3b8";
  ctx.font = "10.5px system-ui, sans-serif";
  ctx.textAlign = "right";
  ctx.fillText("100%", pL - 5, pT + 8);
  ctx.fillText("50%", pL - 5, pT + ph * 0.5 + 4);
  ctx.fillText("0%", pL - 5, pT + ph);

  for (let t = 0; t <= tMax; t += 100) {
    const tx = mx(t);
    ctx.textAlign = "center";
    ctx.fillText(`${t}s`, tx, h - 7);
  }

  // Plot SOC (0..100%), Power (0..22 kW -> 0..100%), Swing (0..60 deg -> 0..100%)
  function plotSeries(fn, color, lw) {
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    ctx.beginPath();
    for (let i = 0; i < tel.length; i++) {
      const x = mx(tel[i].t_s);
      const y = pT + ph * (1.0 - clamp(fn(tel[i]), 0, 1));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
  plotSeries((p) => p.power_kw / 24.0, "rgba(56, 189, 248, 0.75)", 1.5);
  plotSeries((p) => p.swing_deg / 60.0, "rgba(245, 158, 11, 0.72)", 1.4);
  plotSeries((p) => p.soc_pct / 100.0, "#10b981", 2.4);

  // Legend
  ctx.font = "11px system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.fillStyle = "#34d399"; ctx.fillText("━ SOC (%)", pL + 8, pT + 12);
  ctx.fillStyle = "#38bdf8"; ctx.fillText("━ 功率 (0-24kW)", pL + 78, pT + 12);
  ctx.fillStyle = "#fbbf24"; ctx.fillText("━ 摆角 (0-60°)", pL + 178, pT + 12);

  // Playhead cursor
  const cx = mx(tel[idx].t_s);
  ctx.strokeStyle = "#f8fafc";
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(cx, pT); ctx.lineTo(cx, pT + ph); ctx.stroke();
}

// =========================================================================
// TAB 2: Live In-Browser 51-State Rust (1987) Bellman Sandbox
// =========================================================================
const sbState = {
  af: "T100S",
  regime: "piece_ton",
  weather: "dry",
  d: 250,
  dh: 63,
  slope: 25,
  road: 160,
  payload: 72.7,
  revMult: 1.0,
  cSwap: 18.66,
  lastCurSol: null,
  lastSweep: null,
  lastDMin: null,
  lastDMax: null,
  lastCurveKey: "",
};

function initSandbox() {
  const presets = {
    std25: { af: "T100S", regime: "piece_ton", weather: "dry", d: 250, dh: 63, slope: 25, road: 160, payload: 72.7, revMult: 1.0, cSwap: 18.66 },
    case80505: { af: "T100S", regime: "piece_ton", weather: "dry", d: 255, dh: -50, slope: 24, road: 150, payload: 70.4, revMult: 1.0, cSwap: 18.66 },
    steep_far: { af: "Future120", regime: "piece_ton", weather: "dry", d: 480, dh: 90, slope: 38, road: 260, payload: 120.0, revMult: 1.0, cSwap: 18.66 },
    mud_after_rain: { af: "T100S", regime: "piece_ton", weather: "wet_clear", d: 300, dh: 63, slope: 28, road: 160, payload: 75.0, revMult: 1.0, cSwap: 18.66 },
  };

  function syncUiToState() {
    document.querySelectorAll("#sb-airframe-btns button").forEach((b) => b.classList.toggle("active", b.dataset.af === sbState.af));
    document.querySelectorAll("#sb-regime-btns button").forEach((b) => b.classList.toggle("active", b.dataset.regime === sbState.regime));
    document.querySelectorAll("#sb-weather-btns button").forEach((b) => b.classList.toggle("active", b.dataset.weather === sbState.weather));
    document.getElementById("sl-d").value = sbState.d;
    document.getElementById("sl-dh").value = sbState.dh;
    document.getElementById("sl-slope").value = sbState.slope;
    document.getElementById("sl-road").value = sbState.road;
    document.getElementById("sl-payload").value = sbState.payload;
    document.getElementById("sl-rev-mult").value = sbState.revMult;
    document.getElementById("sl-cswap").value = sbState.cSwap;
  }

  document.querySelectorAll("#sb-presets button").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll("#sb-presets button").forEach((x) => x.classList.toggle("active", x === b));
      Object.assign(sbState, presets[b.dataset.preset]);
      syncUiToState();
      updateSandbox();
    });
  });

  const recPayload = { T100S: 72.7, T100: 67.0, T70: 55.0, Future120: 120.0, Future120_215kwh: 105.0 };
  document.querySelectorAll("#sb-airframe-btns button").forEach((b) => {
    b.addEventListener("click", () => {
      sbState.af = b.dataset.af;
      sbState.payload = recPayload[sbState.af] ?? 72.7;
      syncUiToState();
      updateSandbox();
    });
  });

  document.querySelectorAll("#sb-regime-btns button").forEach((b) => {
    b.addEventListener("click", () => {
      sbState.regime = b.dataset.regime;
      syncUiToState();
      updateSandbox();
    });
  });

  document.querySelectorAll("#sb-weather-btns button").forEach((b) => {
    b.addEventListener("click", () => {
      sbState.weather = b.dataset.weather;
      syncUiToState();
      updateSandbox();
    });
  });

  const sliderMap = [
    ["sl-d", "d"],
    ["sl-dh", "dh"],
    ["sl-slope", "slope"],
    ["sl-road", "road"],
    ["sl-payload", "payload"],
    ["sl-rev-mult", "revMult"],
    ["sl-cswap", "cSwap"],
  ];
  sliderMap.forEach(([id, key]) => {
    document.getElementById(id).addEventListener("input", (e) => {
      sbState[key] = Number(e.target.value);
      updateSandbox();
    });
  });

  // Hover tooltips for Chart A and Chart C
  attachBellmanTooltip();
  attachCostBandTooltip();
  updateSandbox();
}

function getEffectivePayload(afKey, qSlider) {
  const phi = (V5_DATA.phi_models || {})[afKey] || (V5_DATA.phi_models || {}).T100S;
  const cap = Number(phi.cap_kg || 93.4);
  return { phi, cap, qEff: Math.min(qSlider, cap) };
}

function updateSandbox() {
  const tStart = performance.now();
  const { phi, cap, qEff } = getEffectivePayload(sbState.af, sbState.payload);
  const pr = V5_DATA.pay_regimes || {};
  const theta = (pr[sbState.regime] || pr.piece_ton || {}).theta || V5_DATA.theta_main;
  const eng = V5_DATA.eng_params || {};

  const wet = sbState.weather === "dry" ? 0 : 1;
  const rainToday = sbState.weather === "rain" ? 1 : 0;
  const windMs = 1.13;
  const elevBaseM = 578.0;

  // Update slider value labels
  document.getElementById("sb-af-cap").textContent = `上限 ${fmt(cap, 1)} kg · ${fmt(phi.nominal_kwh, 2)} kWh`;
  document.getElementById("lbl-d").textContent = `${fmt(sbState.d, 0)} m`;
  document.getElementById("lbl-dh").textContent = `${sbState.dh >= 0 ? "+" : ""}${fmt(sbState.dh, 0)} m`;
  document.getElementById("lbl-slope").textContent = `${fmt(sbState.slope, 0)}°`;
  document.getElementById("lbl-road").textContent = `${fmt(sbState.road, 0)} m`;
  document.getElementById("lbl-payload").textContent =
    sbState.payload > cap ? `${fmt(qEff, 1)} kg (受限于 ${fmt(cap, 1)}kg)` : `${fmt(qEff, 1)} kg`;
  document.getElementById("lbl-rev-mult").textContent = `${fmt(sbState.revMult, 2)}x`;
  document.getElementById("lbl-cswap").textContent = `${fmt(sbState.cSwap, 2)} 元`;

  // Current exact point solution
  const phys = predictLapPhysics(sbState.d, sbState.dh, sbState.slope, elevBaseM, windMs, qEff, phi);
  const curSol = solveBellman51({
    tauS: phys.tauS,
    eWh: phys.eWh,
    qKg: qEff,
    phi,
    theta,
    regime: sbState.regime,
    cSwap: sbState.cSwap,
    revMult: sbState.revMult,
    rainToday,
    engParams: eng,
  });
  const curGround = computeGroundCost(sbState.d, sbState.road, sbState.slope, sbState.dh, wet, eng);
  const pUavCur = curSol.batteryFeasible
    ? expit(Number(eng.gamma || 0.028) * (curGround.cTotal - curSol.cUavYuanT))
    : 0.0;

  // Sweep [50..650 m] (step 40 m -> 16 pts) + tail [800..1400 m] (4 pts)
  // Cached by curveKey so dragging d runs in <0.5 ms and full sweep in <1.8 ms!
  const curveKey = [sbState.af, sbState.regime, sbState.weather, sbState.dh, sbState.slope, sbState.road, qEff.toFixed(2), sbState.revMult.toFixed(3), sbState.cSwap.toFixed(2)].join("|");
  let sweepPts = sbState.lastSweep;
  let dMin = sbState.lastDMin;
  let dMax = sbState.lastDMax;

  if (!sweepPts || sbState.lastCurveKey !== curveKey) {
    sweepPts = [];
    let vWarm = curSol.V;
    for (let d = 50; d <= 650; d += 40) {
      const pD = predictLapPhysics(d, sbState.dh, sbState.slope, elevBaseM, windMs, qEff, phi);
      const sD = _solveBellmanImpl({
        tauS: pD.tauS, eWh: pD.eWh, qKg: qEff, phi, theta,
        regime: sbState.regime, cSwap: sbState.cSwap, revMult: sbState.revMult,
        rainToday, engParams: eng,
      }, vWarm, false);
      vWarm = sD.V;
      const gD = computeGroundCost(d, sbState.road, sbState.slope, sbState.dh, wet, eng);
      const pu = sD.batteryFeasible ? expit(Number(eng.gamma || 0.028) * (gD.cTotal - sD.cUavYuanT)) : 0.0;
      sweepPts.push({ d, cUav: sD.cUavYuanT, cGround: gD.cTotal, pUav: pu, feas: sD.batteryFeasible });
    }

    const extPts = [...sweepPts];
    for (let d = 800; d <= 1400; d += 200) {
      const pD = predictLapPhysics(d, sbState.dh, sbState.slope, elevBaseM, windMs, qEff, phi);
      const sD = _solveBellmanImpl({
        tauS: pD.tauS, eWh: pD.eWh, qKg: qEff, phi, theta,
        regime: sbState.regime, cSwap: sbState.cSwap, revMult: sbState.revMult,
        rainToday, engParams: eng,
      }, vWarm, false);
      vWarm = sD.V;
      const gD = computeGroundCost(d, sbState.road, sbState.slope, sbState.dh, wet, eng);
      const pu = sD.batteryFeasible ? expit(Number(eng.gamma || 0.028) * (gD.cTotal - sD.cUavYuanT)) : 0.0;
      extPts.push({ d, cUav: sD.cUavYuanT, cGround: gD.cTotal, pUav: pu, feas: sD.batteryFeasible });
    }

    let bestSeg = null;
    let curSeg = null;
    for (const pt of extPts) {
      if (pt.feas && pt.pUav >= 0.5) {
        if (!curSeg) curSeg = [pt.d, pt.d, 1];
        else { curSeg[1] = pt.d; curSeg[2]++; }
      } else if (curSeg) {
        if (!bestSeg || curSeg[2] > bestSeg[2]) bestSeg = curSeg;
        curSeg = null;
      }
    }
    if (curSeg && (!bestSeg || curSeg[2] > bestSeg[2])) bestSeg = curSeg;
    dMin = bestSeg ? bestSeg[0] : null;
    dMax = bestSeg ? bestSeg[1] : null;
    sbState.lastCurveKey = curveKey;
  }

  const dtMs = performance.now() - tStart;
  document.getElementById("sb-solve-ms").textContent = `实时求解 ${fmt(dtMs, 2)} ms`;

  sbState.lastCurSol = curSol;
  sbState.lastSweep = sweepPts;
  sbState.lastDMin = dMin;
  sbState.lastDMax = dMax;

  // Update Sandbox KPI Strip & Badges
  const irViolated = curSol.Vb0 < 0;
  const bStarTxt = curSol.socStar !== null
    ? `${fmt(curSol.socStar, 1)} %`
    : (curSol.v1[49] < curSol.v0[49] ? "全程停飞/换电" : "全程续飞至底");
  document.getElementById("sb-kpi-strip").innerHTML = [
    ["内生期望趟数 E[L]", `${fmt(curSol.expLaps, 2)} 趟`, `终点 SOC ${fmt(curSol.expSocEnd, 1)}%`, "#34d399"],
    ["最优换电阈值 b*", bStarTxt, `单趟压降 ${fmt(curSol.drop1, 1)} pp`, "#fbbf24"],
    ["单架次净利润", `${curSol.expNetProfit >= 0 ? "+" : ""}${fmt(curSol.expNetProfit, 1)} 元`, `V(98%)=${fmt(curSol.Vb0, 1)} 元`, irViolated ? "#f43f5e" : "#10b981"],
    ["内生无人机成本", `${fmt(curSol.cUavYuanT, 1)} 元/吨`, `产能 ${fmt(curSol.utilizationTHr, 2)} t/h · 地面 ${fmt(curGround.cTotal, 1)} 元/t`, "#38bdf8"],
    ["选择无人机 P(UAV)", `${fmt(pUavCur * 100, 1)} %`, curSol.batteryFeasible ? (dMin !== null ? `优势带 [${dMin}, ${dMax}] m` : "地面运输更优") : "单趟电量超限", curSol.batteryFeasible ? "#a7f3d0" : "#f43f5e"],
  ]
    .map(
      ([lbl, val, sub, col]) => `
      <div class="sb-kpi">
        <div class="sb-kpi-lbl">${lbl}</div>
        <div class="sb-kpi-val num" style="color:${col}">${val}</div>
        <div class="sb-kpi-sub num">${sub}</div>
      </div>`
    )
    .join("");

  document.getElementById("sb-regime-alert").innerHTML = irViolated
    ? `<div class="callout callout-rose" style="margin-top:0;margin-bottom:12px;"><strong>参与约束 IR 预警 (V(b0) = ${fmt(curSol.Vb0, 1)} 元 &lt; 0)：</strong>在当前计酬体制与运价下，单趟边际激励不足以覆盖飞行时间机会成本与换电损耗，理性飞手长期不愿持续开工。</div>`
    : (!curSol.batteryFeasible
      ? `<div class="callout callout-amber" style="margin-top:0;margin-bottom:12px;"><strong>单趟电池硬约束警告：</strong>当前航距/载荷单趟消耗 ${fmt(curSol.drop1, 1)} pp SOC，返航余电将低于 8% 安全红线，需下调航距或单趟载重。</div>`
      : "");

  document.getElementById("badge-bstar").textContent = curSol.socStar !== null ? `b* = ${fmt(curSol.socStar, 1)}%` : bStarTxt;
  document.getElementById("badge-pmf-exp").textContent = `E[L] = ${fmt(curSol.expLaps, 2)} 趟 · 净利 ${fmt(curSol.expNetProfit, 1)} 元`;
  document.getElementById("badge-band").textContent = dMin !== null ? `经济服务带 [${dMin}, ${dMax}] m` : "当前坡距下地面运输占优";
  document.getElementById("badge-lap-phys").textContent = `单趟 ${fmt(phys.tauS, 1)} s · ${fmt(phys.eWh, 0)} Wh`;

  drawBellmanPolicyChart(curSol, theta);
  drawLapPmfChart(curSol);
  drawCostBandChart(sweepPts, dMin, dMax);
}

function drawBellmanPolicyChart(sol, theta) {
  const cv = document.getElementById("cv-bellman-policy");
  const info = prepCanvas(cv);
  if (!info) return;
  const { ctx, w, h } = info;

  const mL = 50, mR = 46, mT = 22, mB = 34;
  const pw = w - mL - mR, ph = h - mT - mB;
  const mx = (soc) => mL + (soc / 100.0) * pw;

  const vAll = [...sol.v1, ...sol.v0];
  let vMin = Math.min(...vAll);
  let vMax = Math.max(...vAll);
  const padV = Math.max(12, (vMax - vMin) * 0.14);
  vMin -= padV; vMax += padV;
  const myV = (v) => mT + ph - ((v - vMin) / Math.max(vMax - vMin, 1)) * ph;
  const myP = (p) => mT + ph - clamp(p, 0, 1) * ph;

  ctx.fillStyle = "#0a101d";
  ctx.fillRect(0, 0, w, h);

  // Low SOC risk zone shading (b < b_safe)
  const bSafe = Number(theta.b_safe || 20.9);
  ctx.fillStyle = "rgba(244, 63, 94, 0.10)";
  ctx.fillRect(mL, mT, mx(bSafe) - mL, ph);

  // Grid
  ctx.strokeStyle = "rgba(51,65,85,0.38)";
  ctx.lineWidth = 1;
  ctx.font = "11px system-ui, sans-serif";
  for (let k = 0; k <= 4; k++) {
    const gy = mT + (k / 4) * ph;
    ctx.beginPath(); ctx.moveTo(mL, gy); ctx.lineTo(mL + pw, gy); ctx.stroke();
    const vv = vMax - (k / 4) * (vMax - vMin);
    ctx.fillStyle = "#94a3b8"; ctx.textAlign = "right";
    ctx.fillText(`${fmt(vv, 0)}元`, mL - 6, gy + 4);
    ctx.fillStyle = "#7dd3fc"; ctx.textAlign = "left";
    ctx.fillText(`${100 - k * 25}%`, mL + pw + 6, gy + 4);
  }
  for (let s = 0; s <= 100; s += 20) {
    const gx = mx(s);
    ctx.beginPath(); ctx.moveTo(gx, mT); ctx.lineTo(gx, mT + ph); ctx.stroke();
    ctx.fillStyle = "#94a3b8"; ctx.textAlign = "center";
    ctx.fillText(`${s}%`, gx, h - 12);
  }

  // Optimal b* vertical marker
  if (sol.socStar !== null) {
    const sx = mx(sol.socStar);
    ctx.save();
    ctx.strokeStyle = "#fbbf24";
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.moveTo(sx, mT); ctx.lineTo(sx, mT + ph); ctx.stroke();
    ctx.restore();
    ctx.fillStyle = "#fbbf24";
    ctx.font = "bold 11px system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(`b*=${fmt(sol.socStar, 1)}%`, Math.min(sx + 5, mL + pw - 62), mT + 14);
  }

  // V(swap) dashed amber line
  ctx.save();
  ctx.strokeStyle = "#f59e0b";
  ctx.setLineDash([6, 4]);
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  for (let i = 0; i < 51; i++) {
    const x = mx(SOC_GRID[i]), y = myV(sol.v0[i]);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.restore();

  // V(continue) solid emerald
  ctx.strokeStyle = "#10b981";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  for (let i = 0; i < 51; i++) {
    const x = mx(SOC_GRID[i]), y = myV(sol.v1[i]);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // P(continue) dotted cyan
  ctx.save();
  ctx.strokeStyle = "#38bdf8";
  ctx.setLineDash([2, 3]);
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  for (let i = 0; i < 51; i++) {
    const x = mx(SOC_GRID[i]), y = myP(sol.pCont[i]);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.restore();

  // Legend
  ctx.font = "11px system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.fillStyle = "#34d399"; ctx.fillText("━ V(续飞)", mL + 8, mT + 14);
  ctx.fillStyle = "#fbbf24"; ctx.fillText("┅ V(换电)", mL + 74, mT + 14);
  ctx.fillStyle = "#38bdf8"; ctx.fillText("┈ P(续飞)", mL + 142, mT + 14);
}

function attachBellmanTooltip() {
  const cv = document.getElementById("cv-bellman-policy");
  const tt = document.getElementById("tt-bellman");
  cv.addEventListener("mousemove", (e) => {
    const sol = sbState.lastCurSol;
    if (!sol) return;
    const rect = cv.getBoundingClientRect();
    const mL = 50, mR = 46;
    const pw = rect.width - mL - mR;
    const u = clamp((e.clientX - rect.left - mL) / Math.max(pw, 1), 0, 1);
    const idx = Math.round(u * 50);
    tt.style.display = "block";
    tt.style.left = `${Math.min(rect.width - 175, Math.max(8, e.clientX - rect.left + 12))}px`;
    tt.style.top = `${Math.max(8, e.clientY - rect.top - 48)}px`;
    tt.innerHTML = `<div class="num"><strong>SOC ${SOC_GRID[idx]}%</strong><br>V(续飞): <span style="color:#34d399">${fmt(sol.v1[idx], 2)} 元</span><br>V(换电): <span style="color:#fbbf24">${fmt(sol.v0[idx], 2)} 元</span><br>P(续飞): <span style="color:#38bdf8">${fmt(sol.pCont[idx] * 100, 1)}%</span></div>`;
  });
  cv.addEventListener("mouseleave", () => { tt.style.display = "none"; });
}

function drawLapPmfChart(sol) {
  const cv = document.getElementById("cv-lap-pmf");
  const info = prepCanvas(cv);
  if (!info) return;
  const { ctx, w, h } = info;
  const pmf = sol.lapPmf;
  const mL = 44, mR = 16, mT = 24, mB = 34;
  const pw = w - mL - mR, ph = h - mT - mB;
  const yMax = Math.max(0.32, Math.max(...pmf) * 1.22);

  ctx.fillStyle = "#0a101d";
  ctx.fillRect(0, 0, w, h);

  ctx.strokeStyle = "rgba(51,65,85,0.38)";
  ctx.lineWidth = 1;
  ctx.font = "11px system-ui, sans-serif";
  for (let k = 0; k <= 4; k++) {
    const gy = mT + (k / 4) * ph;
    ctx.beginPath(); ctx.moveTo(mL, gy); ctx.lineTo(mL + pw, gy); ctx.stroke();
    ctx.fillStyle = "#94a3b8"; ctx.textAlign = "right";
    ctx.fillText(`${fmt((1 - k / 4) * yMax * 100, 0)}%`, mL - 6, gy + 4);
  }

  const step = pw / 12;
  for (let i = 0; i < 12; i++) {
    const gx = mL + (i + 0.5) * step;
    const bh = (pmf[i] / yMax) * ph;
    const bw = Math.max(10, step * 0.62);
    const by = mT + ph - bh;
    const isPeak = pmf[i] === Math.max(...pmf);
    ctx.fillStyle = isPeak ? "#10b981" : "#0ea5e9";
    drawRoundedRect(ctx, gx - bw / 2, by, bw, bh, 4);
    ctx.fill();
    ctx.fillStyle = "#cbd5e1";
    ctx.textAlign = "center";
    ctx.fillText(`${i + 1}`, gx, h - 12);
    if (pmf[i] >= 0.015) {
      ctx.fillStyle = isPeak ? "#34d399" : "#e2e8f0";
      ctx.font = "10px system-ui, sans-serif";
      ctx.fillText(`${fmt(pmf[i] * 100, 1)}%`, gx, by - 4);
      ctx.font = "11px system-ui, sans-serif";
    }
  }

  // Expected laps vertical indicator
  const ex = mL + (sol.expLaps - 0.5) * step;
  ctx.save();
  ctx.strokeStyle = "#fbbf24";
  ctx.setLineDash([4, 4]);
  ctx.lineWidth = 1.8;
  ctx.beginPath(); ctx.moveTo(ex, mT); ctx.lineTo(ex, mT + ph); ctx.stroke();
  ctx.restore();
  ctx.fillStyle = "#fbbf24";
  ctx.font = "bold 11.5px system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(`E[L]=${fmt(sol.expLaps, 2)} 趟`, Math.min(ex + 5, mL + pw - 95), mT + 14);
}

function drawCostBandChart(pts, dMin, dMax) {
  const cv = document.getElementById("cv-cost-band");
  const info = prepCanvas(cv);
  if (!info) return;
  const { ctx, w, h } = info;
  if (!pts || !pts.length) return;

  const mL = 54, mR = 20, mT = 26, mB = 34;
  const pw = w - mL - mR, ph = h - mT - mB;
  const mx = (d) => mL + ((d - 50) / 600.0) * pw;

  const vals = pts.flatMap((p) => [p.cUav, p.cGround]);
  const yMax = Math.max(220, Math.min(850, Math.max(...vals) * 1.08));
  const my = (c) => mT + ph - (clamp(c, 0, yMax) / yMax) * ph;

  ctx.fillStyle = "#0a101d";
  ctx.fillRect(0, 0, w, h);

  // Shaded economic service band within [50..650]
  if (dMin !== null && dMax !== null && dMax >= 50 && dMin <= 650) {
    const bx0 = mx(clamp(dMin, 50, 650));
    const bx1 = mx(clamp(dMax, 50, 650));
    ctx.fillStyle = "rgba(16, 185, 129, 0.14)";
    ctx.fillRect(bx0, mT, Math.max(2, bx1 - bx0), ph);
    ctx.fillStyle = "#34d399";
    ctx.font = "bold 11px system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(`无人机优势服务带 [${dMin}, ${dMax}] m`, Math.min(bx0 + 6, w - 210), mT + 15);
  }

  // Grid
  ctx.strokeStyle = "rgba(51,65,85,0.38)";
  ctx.lineWidth = 1;
  ctx.font = "11px system-ui, sans-serif";
  for (let k = 0; k <= 4; k++) {
    const gy = mT + (k / 4) * ph;
    ctx.beginPath(); ctx.moveTo(mL, gy); ctx.lineTo(mL + pw, gy); ctx.stroke();
    ctx.fillStyle = "#94a3b8"; ctx.textAlign = "right";
    ctx.fillText(`${fmt((1 - k / 4) * yMax, 0)}元/t`, mL - 6, gy + 4);
  }
  for (let d = 50; d <= 650; d += 100) {
    const gx = mx(d);
    ctx.beginPath(); ctx.moveTo(gx, mT); ctx.lineTo(gx, mT + ph); ctx.stroke();
    ctx.fillStyle = "#94a3b8"; ctx.textAlign = "center";
    ctx.fillText(`${d}m`, gx, h - 12);
  }

  // Ground Cost curve (amber)
  ctx.strokeStyle = "#f59e0b";
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  pts.forEach((p, i) => (i === 0 ? ctx.moveTo(mx(p.d), my(p.cGround)) : ctx.lineTo(mx(p.d), my(p.cGround))));
  ctx.stroke();

  // UAV Cost curve (emerald solid if feasible, dashed rose if infeasible)
  for (let i = 1; i < pts.length; i++) {
    const p0 = pts[i - 1], p1 = pts[i];
    ctx.save();
    if (p1.feas) {
      ctx.strokeStyle = "#10b981";
      ctx.lineWidth = 2.6;
    } else {
      ctx.strokeStyle = "#f43f5e";
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 2.0;
    }
    ctx.beginPath();
    ctx.moveTo(mx(p0.d), my(p0.cUav));
    ctx.lineTo(mx(p1.d), my(p1.cUav));
    ctx.stroke();
    ctx.restore();
  }

  // Current slider d crosshair
  const cx = mx(clamp(sbState.d, 50, 650));
  ctx.save();
  ctx.strokeStyle = "#38bdf8";
  ctx.setLineDash([3, 3]);
  ctx.lineWidth = 1.6;
  ctx.beginPath(); ctx.moveTo(cx, mT); ctx.lineTo(cx, mT + ph); ctx.stroke();
  ctx.restore();

  // Legend
  ctx.font = "11px system-ui, sans-serif";
  ctx.textAlign = "right";
  ctx.fillStyle = "#34d399"; ctx.fillText("━ 无人机内生全成本", w - 18, mT + 15);
  ctx.fillStyle = "#fbbf24"; ctx.fillText("━ 三轮车+人工地面成本", w - 145, mT + 15);
}

function attachCostBandTooltip() {
  const cv = document.getElementById("cv-cost-band");
  const tt = document.getElementById("tt-costband");
  cv.addEventListener("mousemove", (e) => {
    const pts = sbState.lastSweep;
    if (!pts || !pts.length) return;
    const rect = cv.getBoundingClientRect();
    const mL = 54, mR = 20;
    const pw = rect.width - mL - mR;
    const dHover = 50 + clamp((e.clientX - rect.left - mL) / Math.max(pw, 1), 0, 1) * 600;
    let best = pts[0];
    for (const p of pts) if (Math.abs(p.d - dHover) < Math.abs(best.d - dHover)) best = p;
    tt.style.display = "block";
    tt.style.left = `${Math.min(rect.width - 190, Math.max(8, e.clientX - rect.left + 12))}px`;
    tt.style.top = `${Math.max(8, e.clientY - rect.top - 58)}px`;
    tt.innerHTML = `<div class="num"><strong>航距 ${best.d} m</strong><br>无人机成本: <span style="color:#34d399">${fmt(best.cUav, 1)} 元/t</span><br>地面搬运成本: <span style="color:#fbbf24">${fmt(best.cGround, 1)} 元/t</span><br>选择无人机概率: <span style="color:#38bdf8">${fmt(best.pUav * 100, 1)}%</span></div>`;
  });
  cv.addEventListener("mouseleave", () => { tt.style.display = "none"; });
}

// =========================================================================
// TAB 3: Test 0 + Pay Regimes + Tests 1-4
// =========================================================================
let t2ActiveAirframe = "T100";

function renderTab3Static() {
  // 3.0 Test 0 Triangle Alignment
  const t0 = V5_DATA.triangle_alignment || {};
  const status = String(t0.status || "PARTIAL");
  document.getElementById("t0-sub").textContent =
    `总配对网格 N=${fmtInt(t0.n_rows_total)} 行（跨机型合成网格 ${fmtInt(t0.n_synthetic)} + 真实 FABDEM 实飞配对 ${fmtInt(t0.n_real_matched)}）`;
  document.getElementById("t0-status-pill").innerHTML =
    `<span class="pill ${status === "PASSED" ? "pill-emerald" : "pill-amber"}">门禁状态: ${status}</span>`;

  const mjRo = t0.mujoco_vs_reduced_order || {};
  const mjObs = t0.mujoco_vs_real_flights || {};
  const roObs = t0.reduced_order_vs_real_flights || {};

  const edgeRows = [
    ["MuJoCo ↔ 降阶层 (52行)", "单趟时长 tau_s", mjRo.tau_s, "MdAPE≤8%, |bias|≤5%, r≥0.92"],
    ["MuJoCo ↔ 降阶层 (52行)", "单趟电耗 e_wh", mjRo.e_wh, "MdAPE≤8%, |bias|≤5%, r≥0.92"],
    ["MuJoCo ↔ 降阶层 (52行)", "SOC 降幅 pp", mjRo.soc_drop_pp, "MdAPE≤8%, |bias|≤5%, r≥0.92"],
    ["MuJoCo ↔ 实飞 (16条)", "实测单趟时长", mjObs.obs_lap_s, "MdAPE≤15%, |bias|≤8%"],
    ["MuJoCo ↔ 实飞 (16条)", "实测 SOC 降幅", mjObs.obs_lap_pp, "MdAPE≤15%, |bias|≤8%"],
    ["降阶层 ↔ 实飞 (16条)", "实测单趟时长", roObs.obs_lap_s, "MdAPE≤15%, |bias|≤8%"],
    ["降阶层 ↔ 实飞 (16条)", "实测 SOC 降幅", roObs.obs_lap_pp, "MdAPE≤15%, |bias|≤8%"],
  ];

  document.getElementById("t0-edge-table").innerHTML = `
    <table>
      <thead><tr><th>对账边</th><th class="left">物理量</th><th>MdAPE</th><th>Mean Bias</th><th>Pearson r</th><th>门禁</th></tr></thead>
      <tbody>
        ${edgeRows.map(([edge, qty, d = {}, gate]) => {
          const ok = Boolean(d.pass_gate);
          return `<tr title="门禁要求: ${gate}">
            <td>${edge}</td>
            <td class="left">${qty}</td>
            <td class="num">${fmt(d.mdape_pct, 2)}%</td>
            <td class="num">${d.mean_rel_bias_pct >= 0 ? "+" : ""}${fmt(d.mean_rel_bias_pct, 2)}%</td>
            <td class="num">${fmt(d.pearson_r, 4)}</td>
            <td><span class="pill ${ok ? "pill-emerald" : "pill-rose"}">${ok ? "PASS" : "PARTIAL"}</span></td>
          </tr>`;
        }).join("")}
      </tbody>
    </table>`;

  const partialEdges = edgeRows.filter((r) => !(r[2] || {}).pass_gate);
  document.getElementById("t0-partial-note").innerHTML = partialEdges.length
    ? `<div class="callout callout-amber"><strong>如实披露 PARTIAL 项：</strong>${partialEdges.map(([e, q, d]) => `${e} [${q}] (MdAPE=${fmt(d.mdape_pct, 2)}%, bias=${d.mean_rel_bias_pct >= 0 ? "+" : ""}${fmt(d.mean_rel_bias_pct, 2)}%, r=${fmt(d.pearson_r, 4)})`).join("；")}。主要源于实飞样本起始 SOC 与动态风场扰动导致的压降离散度，以及零样本 T100 标度偏差。</div>`
    : `<div class="callout callout-emerald">全部三方对账门禁指标均已通过。</div>`;

  const perAf = mjRo.per_airframe || {};
  document.getElementById("t0-airframe-table").innerHTML = `
    <table>
      <thead><tr><th>机型 (网格数)</th><th>时长 MdAPE / Bias</th><th>电耗 MdAPE / Bias</th><th>SOC 降幅 MdAPE / Bias</th><th>状态</th></tr></thead>
      <tbody>
        ${["T100S", "T100", "T70", "Future120"].map((af) => {
          const d = perAf[af];
          if (!d) return "";
          const eMd = (d.e_wh || {}).mdape_pct ?? 0;
          const warn = eMd > 8.0;
          return `<tr>
            <td><strong>${af}</strong> (n=${d.n})</td>
            <td class="num">${fmt(d.tau.mdape_pct, 2)}% / ${d.tau.mean_rel_bias_pct >= 0 ? "+" : ""}${fmt(d.tau.mean_rel_bias_pct, 2)}%</td>
            <td class="num">${fmt(d.e_wh.mdape_pct, 2)}% / ${d.e_wh.mean_rel_bias_pct >= 0 ? "+" : ""}${fmt(d.e_wh.mean_rel_bias_pct, 2)}%</td>
            <td class="num">${fmt(d.soc_pp.mdape_pct, 2)}% / ${d.soc_pp.mean_rel_bias_pct >= 0 ? "+" : ""}${fmt(d.soc_pp.mean_rel_bias_pct, 2)}%</td>
            <td><span class="pill ${warn ? "pill-amber" : "pill-emerald"}">${warn ? "超8%阈值" : "ALIGNED"}</span></td>
          </tr>`;
        }).join("")}
      </tbody>
    </table>`;

  const sign = t0.upslope_downslope_energy_sign || {};
  const mjE = sign.mj_250m_wh || {}, roE = sign.ro_250m_wh || {};
  const f120al = t0.future120_alignment || {};
  document.getElementById("t0-sign-future-box").innerHTML = `
    <div><strong>物理符号一致性检验 (${sign.sign_match ? "PASS · 载重爬坡 > 下坡" : "CHECK"})：</strong>MuJoCo 250m 电耗：爬坡 (-60m) <strong>${fmt(mjE.dh_minus60_up, 1)} Wh</strong> &gt; 平飞 <strong>${fmt(mjE.dh_0_flat, 1)} Wh</strong> &gt; 下坡 (+60m) <strong>${fmt(mjE.dh_plus60_dn, 1)} Wh</strong>；降阶层同向一致 (${fmt(roE.dh_minus60_up, 1)} / ${fmt(roE.dh_0_flat, 1)} / ${fmt(roE.dh_plus60_dn, 1)} Wh)。</div>
    <div style="margin-top:6px;"><strong>Future120 MuJoCo 网格对齐：</strong>对齐前 τ MdAPE ${fmt(f120al.pre_align_tau_mdape_pct, 2)}% / E MdAPE ${fmt(f120al.pre_align_e_mdape_pct, 2)}% → 对齐后 <strong>τ MdAPE ${fmt(f120al.post_align_tau_mdape_pct, 2)}% / E MdAPE ${fmt(f120al.post_align_e_mdape_pct, 2)}%</strong>。</div>`;

  // 3.1 Pay Regimes
  const pr = V5_DATA.pay_regimes || {};
  const prOrder = ["piece_ton", "per_lap", "daily_wage", "piece_ton_cswap1066"];
  const prNames = {
    piece_ton: "按吨计酬 (主模型)",
    per_lap: "按趟计酬",
    daily_wage: "固定日薪/按天",
    piece_ton_cswap1066: "按吨计酬 (纯电池锚)",
  };
  document.getElementById("pay-regime-table").innerHTML = `
    <table>
      <thead><tr><th>制度假设</th><th>c_swap (元)</th><th>留出 LL_joint</th><th>留出 LL_laps</th><th>BIC</th><th>趟数 MAE</th><th>电量 MAE</th><th>均衡 V(b0)</th><th>IR 检验</th><th class="left">经济学识别含义</th></tr></thead>
      <tbody>
        ${prOrder.map((k) => {
          const d = pr[k];
          if (!d) return "";
          const irOk = Boolean(d.ir_satisfied);
          return `<tr class="${k === "piece_ton" ? "hl-row" : ""}">
            <td><strong>${prNames[k] || k}</strong></td>
            <td class="num">${fmt(d.c_swap_yuan, 2)}</td>
            <td class="num">${fmt(d.ll_test, 1)}</td>
            <td class="num">${fmt(d.ll_laps_test, 1)}</td>
            <td class="num">${fmt(d.bic, 1)}</td>
            <td class="num">${fmt(d.laps_mae, 3)}</td>
            <td class="num">${fmt(d.soc_mae, 2)} pp</td>
            <td class="num" style="font-weight:700;color:${irOk ? "var(--mint)" : "#fda4af"}">${d.mean_V_bstart_yuan >= 0 ? "+" : ""}${fmt(d.mean_V_bstart_yuan, 2)} 元</td>
            <td><span class="pill ${irOk ? "pill-emerald" : "pill-rose"}">${irOk ? "满足 (V≥0)" : "违反 (V<0)"}</span></td>
            <td class="left">${(d.economic_interp || {}).pay_regime_desc || ""}</td>
          </tr>`;
        }).join("")}
      </tbody>
    </table>`;

  const th = V5_DATA.theta_main || {};
  const se = (pr.piece_ton || {}).se || {};
  document.getElementById("theta-main-strip").innerHTML = `
    <div style="display:flex;flex-wrap:wrap;gap:8px;">
      ${[
        ["计件运价 rev", `${fmt(th.rev_param, 2)} ± ${fmt(se.rev_param, 2)} 元/t`],
        ["时间机会成本 w_time", `${fmt(th.w_time, 2)} ± ${fmt(se.w_time, 1)} 元/h`],
        ["边际电费 c_elec", `${fmt(th.c_elec, 3)} ± ${fmt(se.c_elec, 2)} 元/kWh`],
        ["低电厌恶 λ_risk", `${fmt(th.lambda_risk, 3)} ± ${fmt(se.lambda_risk, 3)}`],
        ["安全拐点 b_safe", `${fmt(th.b_safe, 2)} ± ${fmt(se.b_safe, 2)} %`],
        ["极值尺度 σ_ε", `${fmt(th.sigma_eps, 2)} ± ${fmt(se.sigma_eps, 2)} 元`],
        ["早停风险 h_pile", `${fmt(th.h_pile, 4)} ± ${fmt(se.h_pile, 4)}`],
      ].map(([k, v]) => `<div class="chip"><span>${k}：</span><strong class="num">${v}</strong></div>`).join("")}
    </div>`;

  // 3.2 Test 1
  const t1 = V5_DATA.test1_tail_bias || {};
  document.getElementById("t1-title").textContent =
    `检验 1 · 留出山场趟数/电量误差与分箱尾部偏误对比 (N=${fmtInt(t1.n_test)}, ${fmtInt(t1.n_test_sites)} 独立山场)`;

  const t1Models = [
    ["V5_IRL", "V5 结构IRL"],
    ["BlackBox_GBDT", "黑箱 GBDT"],
    ["Physics_90DOD", "物理 90%DoD"],
    ["Student", "学生工程公式"],
  ];
  document.getElementById("t1-table").innerHTML = `
    <table>
      <thead><tr><th>模型</th><th>Laps MAE</th><th>SOC MAE (pp)</th><th>Wh MAE</th><th>Wasserstein W1</th><th>1–2趟偏误 (趟 / pp)</th><th>3–5趟偏误 (趟 / pp)</th><th>6–10趟偏误 (趟 / pp)</th></tr></thead>
      <tbody>
        ${t1Models.map(([mk, ml]) => {
          const d = t1[mk] || {};
          const b12 = d.bin_1_2 || {}, b35 = d.bin_3_5 || {}, b610 = d.bin_6_10 || {};
          return `<tr class="${mk === "V5_IRL" ? "hl-row" : ""}">
            <td><strong>${ml}</strong></td>
            <td class="num">${fmt(d.laps_mae, 3)}</td>
            <td class="num">${fmt(d.soc_mae, 2)}</td>
            <td class="num">${fmt(d.wh_mae, 1)}</td>
            <td class="num" style="font-weight:700;color:${mk === "V5_IRL" ? "var(--mint)" : "var(--text)"}">${fmt(d.wasserstein_laps, 3)}</td>
            <td class="num">${b12.laps_bias >= 0 ? "+" : ""}${fmt(b12.laps_bias, 2)} / ${b12.soc_bias >= 0 ? "+" : ""}${fmt(b12.soc_bias, 1)}</td>
            <td class="num">${b35.laps_bias >= 0 ? "+" : ""}${fmt(b35.laps_bias, 2)} / ${b35.soc_bias >= 0 ? "+" : ""}${fmt(b35.soc_bias, 1)}</td>
            <td class="num">${b610.laps_bias >= 0 ? "+" : ""}${fmt(b610.laps_bias, 2)} / ${b610.soc_bias >= 0 ? "+" : ""}${fmt(b610.soc_bias, 1)}</td>
          </tr>`;
        }).join("")}
      </tbody>
    </table>`;

  // 3.3 Test 2 toggle
  document.querySelectorAll("#t2-af-toggle button").forEach((b) => {
    b.addEventListener("click", () => {
      t2ActiveAirframe = b.dataset.t2;
      document.querySelectorAll("#t2-af-toggle button").forEach((x) => x.classList.toggle("active", x === b));
      renderTest2Section();
    });
  });

  // 3.4 Test 3 Table & Tea Mountain Note
  const t3 = V5_DATA.test3_rain_shock || {};
  const regs = t3.regimes || [];
  document.getElementById("t3-table").innerHTML = `
    <table>
      <thead><tr><th>天气状态 (样本量)</th><th>实测架次/日 (倍率)</th><th>实测同山场倍率</th><th>实测中位距 (m)</th><th>模型 P(UAV)</th><th>模型有效作业率 (倍率)</th><th>预测期望作业距 (m)</th><th>地面 vs 无人机成本 (元/t)</th></tr></thead>
      <tbody>
        ${regs.map((r) => `
          <tr>
            <td><strong>${r.name}</strong> (n=${fmtInt(r.obs_n)})</td>
            <td class="num">${fmt(r.obs_sorties_per_date, 1)} (${fmt(r.obs_daily, 2)}x)</td>
            <td class="num" style="color:var(--cyan);font-weight:700;">${fmt(r.obs_within_site_ratio, 2)}x</td>
            <td class="num">${fmt(r.obs_med_range_m, 1)}</td>
            <td class="num">${fmt(r.pred_p_uav, 3)}</td>
            <td class="num" style="color:var(--gold);font-weight:700;">${fmt(r.pred_eff_rate, 3)} (${fmt(r.pred_daily, 2)}x)</td>
            <td class="num">${fmt(r.pred_expected_range_m, 1)}</td>
            <td class="num">${fmt(r.pred_c_ground_yuan_t, 1)} vs ${fmt(r.pred_c_uav_yuan_t, 1)}</td>
          </tr>`).join("")}
      </tbody>
    </table>`;

  document.getElementById("t3-tea-callout").innerHTML = `
    <div><strong>外生雨后脉冲识别结果：</strong>模型仅用「前干今晴」(n=${fmtInt(t3.n_dry_t100s_total)}) 校准后，外推「前湿今晴 / 前湿今雨」停雨恢复脉冲为 <strong>${fmt(t3.pulse_pred_ratio, 2)}x</strong>（实测日均架次脉冲 <strong>${fmt(t3.pulse_obs_ratio, 2)}x</strong>），纯晴湿跃迁 P(UAV) 升幅 <strong>${fmt(t3.wet_adoption_pred_jump, 2)}x</strong>，作业距外推 +${fmt(t3.pred_wet_range_shift_m, 1)} m（实测 +${fmt(t3.obs_wet_range_shift_m, 1)} m）。</div>
    <div style="margin-top:6px;"><strong>区域对照标注 · 茶山 75.39 万地块·日安全对照背景：</strong>与高密度路网下地面采运持续可观测的「茶山 75.39 万地块·日」安全对照背景不同，竹山深山毛竹在雨后泥泞期（前湿今晴）面临三轮车与陡坡人工搬运成本陡增（${fmt((regs[0] || {}).pred_c_ground_yuan_t, 1)} → ${fmt((regs[1] || {}).pred_c_ground_yuan_t, 1)} 元/t），从而在不重训任何飞手偏好参数的前提下内生触发无人机作业渗透率与运距向远端偏移。</div>`;

  // 3.5 Test 4 Grid Table & Caveat
  const t4 = V5_DATA.test4_distance_band_and_120kg || {};
  const g16 = t4.grid_4x4 || [];
  document.getElementById("t4-grid-table").innerHTML = `
    <table>
      <thead><tr><th>坡度分层</th><th class="left">距路分层</th><th>实飞样本数</th><th>中位坡度 / 距路</th><th>内生服务带 [d_min, d_max]</th><th>实测 [P05, P50, P95] (m)</th><th>C_UAV vs C_Ground @250m</th></tr></thead>
      <tbody>
        ${g16.map((c) => {
          const bandStr = (c.d_min !== null && c.d_max !== null)
            ? `<span style="color:var(--mint);font-weight:700;">[${fmt(c.d_min, 0)}, ${fmt(c.d_max, 0)}] m</span>`
            : `<span style="color:var(--text-muted);">地面更优 [None, None]</span>`;
          return `<tr>
            <td><strong>${c.slope_label}</strong></td>
            <td class="left">${c.road_label}</td>
            <td class="num">${fmtInt(c.n_obs)}</td>
            <td class="num">${fmt(c.med_slope, 1)}° / ${fmt(c.med_road_m, 0)}m</td>
            <td class="num">${bandStr}</td>
            <td class="num">[${fmt(c.obs_p05, 0)}, ${fmt(c.obs_p50, 0)}, ${fmt(c.obs_p95, 0)}]</td>
            <td class="num">${fmt(c.c_uav_at_250, 1)} vs ${fmt(c.c_ground_at_250, 1)} 元/t</td>
          </tr>`;
        }).join("")}
      </tbody>
    </table>`;

  document.getElementById("t4-caveat-box").innerHTML =
    `<strong>“太近不吊”未飞分母诚实披露：</strong>${String(t4.denominator_caveat || "")}`;
}

function renderTest2Section() {
  const t2 = V5_DATA.test2_zeroshot_transfer || {};
  const sub = t2[t2ActiveAirframe] || t2.T100 || {};
  const obs = sub.Observed || {};
  const rows = [
    ["Observed", "真实观测", obs.mean_laps, obs.med_laps, null, null, null],
    ["V5_IRL_physics_swap", "V5 IRL (完整物理替换)", (sub.V5_IRL_physics_swap || {}).mean_laps, (sub.V5_IRL_physics_swap || {}).med_laps, (sub.V5_IRL_physics_swap || {}).laps_mae, (sub.V5_IRL_physics_swap || {}).soc_mae, (sub.V5_IRL_physics_swap || {}).wasserstein_laps],
    ["V5_IRL_mass_scaled", "V5 IRL (纯动量缩放)", (sub.V5_IRL_mass_scaled || {}).mean_laps, (sub.V5_IRL_mass_scaled || {}).med_laps, (sub.V5_IRL_mass_scaled || {}).laps_mae, (sub.V5_IRL_mass_scaled || {}).soc_mae, (sub.V5_IRL_mass_scaled || {}).wasserstein_laps],
    ["BlackBox_GBDT_T100S", "黑箱 GBDT (T100S 直推)", (sub.BlackBox_GBDT_T100S || {}).mean_laps, (sub.BlackBox_GBDT_T100S || {}).med_laps, (sub.BlackBox_GBDT_T100S || {}).laps_mae, (sub.BlackBox_GBDT_T100S || {}).soc_mae, (sub.BlackBox_GBDT_T100S || {}).wasserstein_laps],
    ["Physics_90DOD", "物理 90% DoD", (sub.Physics_90DOD || {}).mean_laps, (sub.Physics_90DOD || {}).med_laps, (sub.Physics_90DOD || {}).laps_mae, (sub.Physics_90DOD || {}).soc_mae, (sub.Physics_90DOD || {}).wasserstein_laps],
    ["Student", "学生工程公式", (sub.Student || {}).mean_laps, (sub.Student || {}).med_laps, (sub.Student || {}).laps_mae, (sub.Student || {}).soc_mae, (sub.Student || {}).wasserstein_laps],
  ];
  document.getElementById("t2-table").innerHTML = `
    <table>
      <thead><tr><th>${t2ActiveAirframe} (n=${fmtInt(sub.n_laps)})</th><th>均值 / 中位趟</th><th>Laps MAE</th><th>SOC MAE</th><th>W1</th></tr></thead>
      <tbody>
        ${rows.map(([k, lbl, meanL, medL, lMae, sMae, w1]) => `
          <tr class="${k === "V5_IRL_physics_swap" ? "hl-row" : ""}">
            <td><strong>${lbl}</strong></td>
            <td class="num">${fmt(meanL, 3)} / ${fmt(medL, 0)}</td>
            <td class="num">${lMae === null ? "—" : fmt(lMae, 3)}</td>
            <td class="num">${sMae === null ? "—" : fmt(sMae, 2) + " pp"}</td>
            <td class="num">${w1 === null ? "—" : fmt(w1, 3)}</td>
          </tr>`).join("")}
      </tbody>
    </table>`;

  const note = t2ActiveAirframe === "T100"
    ? `<div class="callout callout-emerald"><strong>T100 零样本迁移验证 (n=${fmtInt(sub.n_laps)})：</strong>在不重新拟合飞手偏好 θ 的前提下，V5_IRL 精准追踪 T100 因自重更重、电耗更高而呈现的趟数左移（预测均值 ${fmt((sub.V5_IRL_physics_swap || {}).mean_laps, 3)} vs 实测 ${fmt(obs.mean_laps, 3)} 趟，W1=${fmt((sub.V5_IRL_physics_swap || {}).wasserstein_laps, 3)}），而黑箱 GBDT 停留在 T100S 惯性中导致分布严重右偏（均值 ${fmt((sub.BlackBox_GBDT_T100S || {}).mean_laps, 3)}，中位误判为 5 趟）。</div>`
    : `<div class="callout callout-amber"><strong>T70 零样本迁移诚实评估 (n=${fmtInt(sub.n_laps)})：</strong>T70 机型（1.54 kWh 小电池、65 kg 载重）实测均值为 ${fmt(obs.mean_laps, 3)} 趟；V5 完整物理替换预测 ${fmt((sub.V5_IRL_physics_swap || {}).mean_laps, 3)} 趟（SOC MAE=${fmt((sub.V5_IRL_physics_swap || {}).soc_mae, 2)} pp 全模型最低），但 Laps MAE (1.016) 较工程基准高，仍优于纯动量缩放 (${fmt((sub.V5_IRL_mass_scaled || {}).mean_laps, 3)}) 与黑箱 GBDT (${fmt((sub.BlackBox_GBDT_T100S || {}).mean_laps, 3)})。</div>`;
  document.getElementById("t2-note").innerHTML = note;
  drawTest2Chart();
}

function drawTab3Charts() {
  drawTest1BiasChart();
  drawTest1PmfChart();
  drawTest2Chart();
  drawTest3Charts();
  drawTest4Chart();
}

function drawTest1BiasChart() {
  const cv = document.getElementById("cv-t1-bias");
  const info = prepCanvas(cv);
  if (!info) return;
  const { ctx, w, h } = info;
  const t1 = V5_DATA.test1_tail_bias || {};
  const models = [
    ["V5_IRL", "V5 IRL", "#10b981"],
    ["BlackBox_GBDT", "GBDT", "#f43f5e"],
    ["Physics_90DOD", "90%DoD", "#f59e0b"],
    ["Student", "学生基线", "#818cf8"],
  ];
  const bins = [["bin_1_2", "1–2 趟 (尾单)"], ["bin_3_5", "3–5 趟 (主区)"], ["bin_6_10", "6–10 趟 (高续航)"]];
  const vals = models.flatMap(([mk]) => bins.map(([bk]) => ((t1[mk] || {})[bk] || {}).laps_bias || 0));
  const maxAbs = Math.max(1.8, Math.max(...vals.map((v) => Math.abs(v))) * 1.18);

  const mL = 46, mR = 14, mT = 34, mB = 34;
  const pw = w - mL - mR, ph = h - mT - mB;
  const midY = mT + ph / 2;

  ctx.fillStyle = "#0a101d";
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = "#e2e8f0";
  ctx.font = "bold 12px system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText("分箱有向趟数偏误 (预测 - 实测)", 12, 18);

  for (const tv of [-maxAbs, -maxAbs / 2, 0, maxAbs / 2, maxAbs]) {
    const gy = midY - (tv / maxAbs) * (ph / 2);
    ctx.strokeStyle = tv === 0 ? "rgba(148,163,184,0.65)" : "rgba(51,65,85,0.38)";
    ctx.lineWidth = tv === 0 ? 1.4 : 1;
    ctx.beginPath(); ctx.moveTo(mL, gy); ctx.lineTo(mL + pw, gy); ctx.stroke();
    ctx.fillStyle = "#94a3b8"; ctx.font = "10.5px system-ui, sans-serif"; ctx.textAlign = "right";
    ctx.fillText(tv === 0 ? "0.0" : `${tv > 0 ? "+" : ""}${fmt(tv, 1)}`, mL - 5, gy + 4);
  }

  const gStep = pw / bins.length;
  const bw = Math.min(20, (gStep * 0.72) / models.length);
  const gap = 4;
  bins.forEach(([bk, blbl], gi) => {
    const gx = mL + (gi + 0.5) * gStep;
    ctx.fillStyle = "#cbd5e1"; ctx.font = "11px system-ui, sans-serif"; ctx.textAlign = "center";
    ctx.fillText(blbl, gx, h - 10);
    const totW = models.length * bw + (models.length - 1) * gap;
    const x0 = gx - totW / 2;
    models.forEach(([mk, , col], mi) => {
      const v = ((t1[mk] || {})[bk] || {}).laps_bias || 0;
      const bx = x0 + mi * (bw + gap);
      const bh = (v / maxAbs) * (ph / 2);
      ctx.fillStyle = col;
      if (bh >= 0) ctx.fillRect(bx, midY - bh, bw, bh);
      else ctx.fillRect(bx, midY, bw, -bh);
      ctx.font = "9.5px system-ui, sans-serif";
      ctx.fillStyle = col;
      ctx.fillText(`${v >= 0 ? "+" : ""}${fmt(v, 2)}`, bx + bw / 2, bh >= 0 ? midY - bh - 4 : midY - bh + 11);
    });
  });

  // Legend top-right
  let lx = w - 236;
  models.forEach(([, lbl, col]) => {
    ctx.fillStyle = col; ctx.fillRect(lx, 10, 8, 8);
    ctx.fillStyle = "#cbd5e1"; ctx.font = "10.5px system-ui, sans-serif"; ctx.textAlign = "left";
    ctx.fillText(lbl, lx + 11, 18);
    lx += 58;
  });
}

function drawTest1PmfChart() {
  const cv = document.getElementById("cv-t1-pmf");
  const info = prepCanvas(cv);
  if (!info) return;
  const { ctx, w, h } = info;
  const t1 = V5_DATA.test1_tail_bias || {};
  const obs = ((t1.V5_IRL || {}).lap_pmf_obs || []).slice(0, 10);
  const v5 = ((t1.V5_IRL || {}).lap_pmf_pred || []).slice(0, 10);
  const gb = ((t1.BlackBox_GBDT || {}).lap_pmf_pred || []).slice(0, 10);
  const st = ((t1.Student || {}).lap_pmf_pred || []).slice(0, 10);
  const yMax = Math.max(0.36, Math.max(...obs, ...v5, ...gb, ...st) * 1.18);

  const mL = 44, mR = 14, mT = 34, mB = 34;
  const pw = w - mL - mR, ph = h - mT - mB;

  ctx.fillStyle = "#0a101d";
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = "#e2e8f0"; ctx.font = "bold 12px system-ui, sans-serif"; ctx.textAlign = "left";
  ctx.fillText("留出山场 1–10 趟概率分布对齐 (PMF)", 12, 18);

  for (let k = 0; k <= 4; k++) {
    const gy = mT + (k / 4) * ph;
    ctx.strokeStyle = "rgba(51,65,85,0.38)"; ctx.beginPath(); ctx.moveTo(mL, gy); ctx.lineTo(mL + pw, gy); ctx.stroke();
    ctx.fillStyle = "#94a3b8"; ctx.font = "10.5px system-ui, sans-serif"; ctx.textAlign = "right";
    ctx.fillText(`${fmt((1 - k / 4) * yMax * 100, 0)}%`, mL - 5, gy + 4);
  }

  const step = pw / 10;
  obs.forEach((p, i) => {
    const gx = mL + (i + 0.5) * step;
    const bh = (p / yMax) * ph;
    ctx.fillStyle = "rgba(148, 163, 184, 0.35)";
    ctx.fillRect(gx - step * 0.3, mT + ph - bh, step * 0.6, bh);
    ctx.fillStyle = "#cbd5e1"; ctx.font = "11px system-ui, sans-serif"; ctx.textAlign = "center";
    ctx.fillText(`${i + 1}`, gx, h - 10);
  });

  function plotLine(arr, col, dash = []) {
    ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.setLineDash(dash);
    ctx.beginPath();
    arr.forEach((p, i) => {
      const gx = mL + (i + 0.5) * step, gy = mT + ph - (p / yMax) * ph;
      if (i === 0) ctx.moveTo(gx, gy); else ctx.lineTo(gx, gy);
    });
    ctx.stroke();
    arr.forEach((p, i) => {
      const gx = mL + (i + 0.5) * step, gy = mT + ph - (p / yMax) * ph;
      ctx.fillStyle = col; ctx.beginPath(); ctx.arc(gx, gy, 3.2, 0, Math.PI * 2); ctx.fill();
    });
    ctx.restore();
  }
  plotLine(gb, "#f43f5e", [5, 3]);
  plotLine(st, "#818cf8", [2, 3]);
  plotLine(v5, "#10b981", []);

  ctx.font = "10.5px system-ui, sans-serif"; ctx.textAlign = "right";
  ctx.fillStyle = "#94a3b8"; ctx.fillText("█ 实测", w - 185, 18);
  ctx.fillStyle = "#34d399"; ctx.fillText("━ V5 IRL", w - 125, 18);
  ctx.fillStyle = "#f43f5e"; ctx.fillText("┅ GBDT", w - 68, 18);
  ctx.fillStyle = "#818cf8"; ctx.fillText("┈ 学生", w - 14, 18);
}

function drawTest2Chart() {
  const cv = document.getElementById("cv-t2-pmf");
  const info = prepCanvas(cv);
  if (!info) return;
  const { ctx, w, h } = info;
  const t2 = V5_DATA.test2_zeroshot_transfer || {};
  const sub = t2[t2ActiveAirframe] || t2.T100 || {};
  const obs = ((sub.Observed || {}).lap_pmf || []).slice(0, 9);
  const v5p = ((sub.V5_IRL_physics_swap || {}).lap_pmf_pred || []).slice(0, 9);
  const v5m = ((sub.V5_IRL_mass_scaled || {}).lap_pmf_pred || []).slice(0, 9);
  const gb = ((sub.BlackBox_GBDT_T100S || {}).lap_pmf_pred || []).slice(0, 9);
  const yMax = Math.max(0.38, Math.max(...obs, ...v5p, ...v5m, ...gb) * 1.18);

  const mL = 44, mR = 14, mT = 34, mB = 34;
  const pw = w - mL - mR, ph = h - mT - mB;
  ctx.fillStyle = "#0a101d"; ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = "#e2e8f0"; ctx.font = "bold 12px system-ui, sans-serif"; ctx.textAlign = "left";
  ctx.fillText(`${t2ActiveAirframe} 零样本迁移趟数 PMF 对比`, 12, 18);

  for (let k = 0; k <= 4; k++) {
    const gy = mT + (k / 4) * ph;
    ctx.strokeStyle = "rgba(51,65,85,0.38)"; ctx.beginPath(); ctx.moveTo(mL, gy); ctx.lineTo(mL + pw, gy); ctx.stroke();
    ctx.fillStyle = "#94a3b8"; ctx.font = "10.5px system-ui, sans-serif"; ctx.textAlign = "right";
    ctx.fillText(`${fmt((1 - k / 4) * yMax * 100, 0)}%`, mL - 5, gy + 4);
  }

  const step = pw / 9;
  obs.forEach((p, i) => {
    const gx = mL + (i + 0.5) * step;
    const bh = (p / yMax) * ph;
    ctx.fillStyle = "rgba(148, 163, 184, 0.36)";
    ctx.fillRect(gx - step * 0.3, mT + ph - bh, step * 0.6, bh);
    ctx.fillStyle = "#cbd5e1"; ctx.font = "11px system-ui, sans-serif"; ctx.textAlign = "center";
    ctx.fillText(`${i + 1}趟`, gx, h - 10);
  });

  function plotLine(arr, col, dash = []) {
    ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 2.3; ctx.setLineDash(dash);
    ctx.beginPath();
    arr.forEach((p, i) => {
      const gx = mL + (i + 0.5) * step, gy = mT + ph - (p / yMax) * ph;
      if (i === 0) ctx.moveTo(gx, gy); else ctx.lineTo(gx, gy);
    });
    ctx.stroke();
    arr.forEach((p, i) => {
      const gx = mL + (i + 0.5) * step, gy = mT + ph - (p / yMax) * ph;
      ctx.fillStyle = col; ctx.beginPath(); ctx.arc(gx, gy, 3.2, 0, Math.PI * 2); ctx.fill();
    });
    ctx.restore();
  }
  plotLine(gb, "#f43f5e", [5, 3]);
  plotLine(v5m, "#38bdf8", [2, 3]);
  plotLine(v5p, "#10b981", []);

  ctx.font = "10.5px system-ui, sans-serif"; ctx.textAlign = "right";
  ctx.fillStyle = "#94a3b8"; ctx.fillText("█ 实测", w - 210, 18);
  ctx.fillStyle = "#34d399"; ctx.fillText("━ V5物理替换", w - 135, 18);
  ctx.fillStyle = "#38bdf8"; ctx.fillText("┈ 质量标度", w - 70, 18);
  ctx.fillStyle = "#f43f5e"; ctx.fillText("┅ GBDT", w - 14, 18);
}

function drawTest3Charts() {
  const t3 = V5_DATA.test3_rain_shock || {};
  const regs = t3.regimes || [];
  if (!regs.length) return;

  // Panel A: Multipliers
  const cvA = document.getElementById("cv-t3-rates");
  const infoA = prepCanvas(cvA);
  if (infoA) {
    const { ctx, w, h } = infoA;
    const mL = 44, mR = 14, mT = 34, mB = 34;
    const pw = w - mL - mR, ph = h - mT - mB;
    const yMax = Math.max(2.1, ...regs.flatMap((r) => [r.obs_within_site_ratio, r.obs_daily, r.pred_daily])) * 1.15;

    ctx.fillStyle = "#0a101d"; ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = "#e2e8f0"; ctx.font = "bold 12px system-ui, sans-serif"; ctx.textAlign = "left";
    ctx.fillText(`停雨恢复脉冲：实测 ${fmt(t3.pulse_obs_ratio, 2)}x vs 结构预测 ${fmt(t3.pulse_pred_ratio, 2)}x`, 12, 18);

    for (let k = 0; k <= 4; k++) {
      const gy = mT + (k / 4) * ph;
      ctx.strokeStyle = "rgba(51,65,85,0.38)"; ctx.beginPath(); ctx.moveTo(mL, gy); ctx.lineTo(mL + pw, gy); ctx.stroke();
      ctx.fillStyle = "#94a3b8"; ctx.font = "10.5px system-ui, sans-serif"; ctx.textAlign = "right";
      ctx.fillText(`${fmt((1 - k / 4) * yMax, 1)}x`, mL - 5, gy + 4);
    }

    const gStep = pw / regs.length;
    const bw = Math.min(20, gStep * 0.24);
    regs.forEach((r, i) => {
      const gx = mL + (i + 0.5) * gStep;
      const bars = [
        [r.obs_within_site_ratio, "#38bdf8"],
        [r.obs_daily, "#64748b"],
        [r.pred_daily, "#f59e0b"],
      ];
      bars.forEach(([v, col], bi) => {
        const bx = gx + (bi - 1.5) * (bw + 3) + 1.5;
        const bh = (v / yMax) * ph;
        ctx.fillStyle = col;
        ctx.fillRect(bx, mT + ph - bh, bw, bh);
        ctx.font = "9.5px system-ui, sans-serif"; ctx.textAlign = "center";
        ctx.fillText(`${fmt(v, 2)}`, bx + bw / 2, mT + ph - bh - 4);
      });
      ctx.fillStyle = "#cbd5e1"; ctx.font = "11px system-ui, sans-serif"; ctx.textAlign = "center";
      ctx.fillText(r.name, gx, h - 10);
    });
    ctx.font = "10.5px system-ui, sans-serif"; ctx.textAlign = "right";
    ctx.fillStyle = "#38bdf8"; ctx.fillText("█ 同山场实测", w - 150, 18);
    ctx.fillStyle = "#64748b"; ctx.fillText("█ 全网日均", w - 85, 18);
    ctx.fillStyle = "#f59e0b"; ctx.fillText("█ 结构预测", w - 14, 18);
  }

  // Panel B: Range shift & ground cost
  const cvB = document.getElementById("cv-t3-dist");
  const infoB = prepCanvas(cvB);
  if (infoB) {
    const { ctx, w, h } = infoB;
    const mL = 48, mR = 46, mT = 34, mB = 34;
    const pw = w - mL - mR, ph = h - mT - mB;
    const dLo = 240, dHi = 485;
    const cHi = Math.max(260, ...regs.map((r) => r.pred_c_ground_yuan_t)) * 1.15;

    ctx.fillStyle = "#0a101d"; ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = "#e2e8f0"; ctx.font = "bold 12px system-ui, sans-serif"; ctx.textAlign = "left";
    ctx.fillText("雨后泥泞成本反转与作业距外推偏移", 12, 18);

    for (let k = 0; k <= 4; k++) {
      const gy = mT + (k / 4) * ph;
      ctx.strokeStyle = "rgba(51,65,85,0.38)"; ctx.beginPath(); ctx.moveTo(mL, gy); ctx.lineTo(mL + pw, gy); ctx.stroke();
      ctx.fillStyle = "#94a3b8"; ctx.font = "10.5px system-ui, sans-serif"; ctx.textAlign = "right";
      ctx.fillText(`${fmt(dHi - (k / 4) * (dHi - dLo), 0)}m`, mL - 5, gy + 4);
      ctx.fillStyle = "#fda4af"; ctx.textAlign = "left";
      ctx.fillText(`${fmt((1 - k / 4) * cHi, 0)}元`, mL + pw + 5, gy + 4);
    }

    const step = pw / regs.length;
    regs.forEach((r, i) => {
      const gx = mL + (i + 0.5) * step;
      const cgH = (r.pred_c_ground_yuan_t / cHi) * ph;
      const cuH = (r.pred_c_uav_yuan_t / cHi) * ph;
      ctx.fillStyle = "rgba(244, 63, 94, 0.28)";
      ctx.fillRect(gx - 18, mT + ph - cgH, 16, cgH);
      ctx.fillStyle = "rgba(245, 158, 11, 0.30)";
      ctx.fillRect(gx + 2, mT + ph - cuH, 16, cuH);
      ctx.fillStyle = "#cbd5e1"; ctx.font = "11px system-ui, sans-serif"; ctx.textAlign = "center";
      ctx.fillText(r.name, gx, h - 10);
    });

    function plotRange(key, col) {
      ctx.strokeStyle = col; ctx.lineWidth = 2.4; ctx.beginPath();
      regs.forEach((r, i) => {
        const gx = mL + (i + 0.5) * step;
        const gy = mT + ph - ((r[key] - dLo) / (dHi - dLo)) * ph;
        if (i === 0) ctx.moveTo(gx, gy); else ctx.lineTo(gx, gy);
      });
      ctx.stroke();
      regs.forEach((r, i) => {
        const gx = mL + (i + 0.5) * step;
        const gy = mT + ph - ((r[key] - dLo) / (dHi - dLo)) * ph;
        ctx.fillStyle = col; ctx.beginPath(); ctx.arc(gx, gy, 3.8, 0, Math.PI * 2); ctx.fill();
      });
    }
    plotRange("obs_med_range_m", "#38bdf8");
    plotRange("pred_expected_range_m", "#10b981");

    ctx.font = "10.5px system-ui, sans-serif"; ctx.textAlign = "right";
    ctx.fillStyle = "#38bdf8"; ctx.fillText("━ 实测中位距", w - 110, 18);
    ctx.fillStyle = "#34d399"; ctx.fillText("━ 预测作业距", w - 14, 18);
  }
}

function drawTest4Chart() {
  const cv = document.getElementById("cv-t4-bands");
  const info = prepCanvas(cv);
  if (!info) return;
  const { ctx, w, h } = info;
  const t4 = V5_DATA.test4_distance_band_and_120kg || {};
  const bands = t4.slope_bands || [];
  if (!bands.length) return;

  const mL = 105, mR = 85, mT = 30, mB = 30;
  const pw = w - mL - mR, ph = h - mT - mB;
  const maxD = 1500;
  const mx = (d) => mL + (clamp(d, 0, maxD) / maxD) * pw;

  ctx.fillStyle = "#0a101d"; ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = "#e2e8f0"; ctx.font = "bold 12px system-ui, sans-serif"; ctx.textAlign = "left";
  ctx.fillText("分坡度内生服务带 [d_min, d_max] vs 实飞 [P05, P50, P95] (代表距路 P70)", 12, 18);

  for (let d = 0; d <= 1400; d += 200) {
    const gx = mx(d);
    ctx.strokeStyle = "rgba(51,65,85,0.38)"; ctx.beginPath(); ctx.moveTo(gx, mT); ctx.lineTo(gx, mT + ph); ctx.stroke();
    ctx.fillStyle = "#94a3b8"; ctx.font = "10.5px system-ui, sans-serif"; ctx.textAlign = "center";
    ctx.fillText(`${d}m`, gx, h - 10);
  }

  const rowH = ph / bands.length;
  bands.forEach((b, i) => {
    const cy = mT + (i + 0.5) * rowH;
    ctx.fillStyle = "#cbd5e1"; ctx.font = "bold 11.5px system-ui, sans-serif"; ctx.textAlign = "right";
    ctx.fillText(b.label, mL - 10, cy + 4);

    if (b.d_min !== null && b.d_max !== null) {
      const bx0 = mx(b.d_min), bx1 = mx(b.d_max);
      ctx.fillStyle = "rgba(16, 185, 129, 0.30)";
      ctx.strokeStyle = "#10b981";
      ctx.lineWidth = 1.6;
      drawRoundedRect(ctx, bx0, cy - 11, Math.max(4, bx1 - bx0), 16, 4);
      ctx.fill(); ctx.stroke();
      ctx.fillStyle = "#34d399"; ctx.font = "11px system-ui, sans-serif"; ctx.textAlign = "left";
      ctx.fillText(`[${fmt(b.d_min, 0)}, ${fmt(b.d_max, 0)}]m`, bx1 + 8, cy + 1);
    }

    const ox0 = mx(b.obs_p05), ox5 = mx(b.obs_p50), ox9 = mx(b.obs_p95);
    ctx.strokeStyle = "#cbd5e1"; ctx.lineWidth = 2.4;
    ctx.beginPath(); ctx.moveTo(ox0, cy + 9); ctx.lineTo(ox9, cy + 9); ctx.stroke();
    ctx.fillStyle = "#f59e0b";
    ctx.beginPath(); ctx.arc(ox5, cy + 9, 4.5, 0, Math.PI * 2); ctx.fill();
  });

  ctx.font = "10.5px system-ui, sans-serif"; ctx.textAlign = "right";
  ctx.fillStyle = "#34d399"; ctx.fillText("█ 模型预测服务带", w - 140, 18);
  ctx.fillStyle = "#fbbf24"; ctx.fillText("● 实测 P50 ([P05,P95])", w - 14, 18);
}

// =========================================================================
// TAB 4: Future120 Counterfactual & Road Decoupling
// =========================================================================
function renderTab4() {
  const cf = (V5_DATA.test4_distance_band_and_120kg || {}).counterfactual_120kg || {};
  const specs = [
    ["T100S_baseline_72kg", "T100S 实飞均值", "72.7 kg · 2.15 kWh", "pill-slate", "#94a3b8"],
    ["T100S", "T100S 内生最优载重", "90.0 kg · 2.15 kWh", "pill-cyan", "#38bdf8"],
    ["Future120_same_batt_215kwh", "Future120 (同电池)", "105.0 kg · 2.15 kWh", "pill-amber", "#f59e0b"],
    ["Future120", "Future120 (2.80 kWh)", "120.0 kg · 2.80 kWh", "pill-emerald", "#10b981"],
  ];

  const baseCost = (cf.T100S_baseline_72kg || {}).c_uav_yuan_t || 101.9;
  document.getElementById("cf-cards").innerHTML = specs
    .map(([k, title, sub, pCls, col]) => {
      const d = cf[k];
      if (!d) return "";
      const delta = ((d.c_uav_yuan_t - baseCost) / baseCost) * 100.0;
      return `
        <div class="kpi-card" style="border-top:3px solid ${col}">
          <div class="kpi-top"><span class="kpi-title">${title}</span><span class="pill ${pCls}">${k === "T100S_baseline_72kg" ? "基线" : `${delta >= 0 ? "+" : ""}${fmt(delta, 1)}% 成本`}</span></div>
          <div class="kpi-val num" style="color:${col}">${fmt(d.c_uav_yuan_t, 1)} <span style="font-size:13px;font-weight:600;">元/吨</span></div>
          <div class="kpi-desc num">${sub} · 期望 ${fmt(d.expected_laps, 2)} 趟 (终点 ${fmt(d.end_soc, 1)}%) · 产能 <strong>${fmt(d.utilization_t_hr, 2)} t/h</strong> · 服务带 [${fmt(d.d_min, 0)}, ${fmt(d.d_max, 0)}] m</div>
        </div>`;
    })
    .join("");

  document.getElementById("cf-table").innerHTML = `
    <table>
      <thead><tr><th>机型情景 (25°坡, 距路160m, 250m基线)</th><th>最优载重 q*</th><th>电池容量</th><th>内生期望趟数</th><th>终点 SOC</th><th>产能 (t/h)</th><th>内生单位成本 (元/t)</th><th>服务带 [d_min, d_max]</th></tr></thead>
      <tbody>
        ${specs.map(([k, title]) => {
          const d = cf[k];
          if (!d) return "";
          return `<tr class="${k === "Future120" ? "hl-row" : ""}">
            <td><strong>${title}</strong></td>
            <td class="num">${fmt(d.q_kg, 1)} kg</td>
            <td class="num">${fmt(d.nominal_kwh, 2)} kWh</td>
            <td class="num">${fmt(d.expected_laps, 2)} 趟</td>
            <td class="num">${fmt(d.end_soc, 1)}%</td>
            <td class="num" style="font-weight:700;">${fmt(d.utilization_t_hr, 2)}</td>
            <td class="num" style="font-weight:700;color:var(--mint);">${fmt(d.c_uav_yuan_t, 1)}</td>
            <td class="num">[${fmt(d.d_min, 0)}, ${fmt(d.d_max, 0)}] m</td>
          </tr>`;
        }).join("")}
      </tbody>
    </table>`;

  const f120 = cf.Future120 || {};
  const b72 = cf.T100S_baseline_72kg || {};
  document.getElementById("decouple-cards").innerHTML = [
    ["1 · 替代陡坡林道硬化的经济逻辑", `在坡度 &gt;25°、离路距 &gt;150 m 的深山竹林，三轮车+人工地面成本突破 200 元/吨。Future120 将无人机成本压缩至 ${fmt(f120.c_uav_yuan_t, 1)} 元/吨，直接越过陡坡修路门槛，将固定基建投入转化为按吨灵活动态航空运力。`],
    ["2 · 近端切入与远端深挖同步拓宽", `随着单趟载重由 ${fmt(b72.q_kg, 1)} kg 提升至 ${fmt(f120.q_kg, 1)} kg 与 2.80 kWh 电池协同，近端服务边界从 ${fmt(b72.d_min, 0)} m 下探至 ${fmt(f120.d_min, 0)} m 切入三轮车短途腹地，远端直达 ${fmt(f120.d_max, 0)} m 无路深山竹林。`],
    ["3 · 雨后季节性供应连续性保障", `传统山场在降雨及雨后泥泞期（前湿今晴）易因道路湿滑被迫停运；空中吊运免疫地面泥泞系数放大效应（泥泞期无人机采纳倍率 1.53x），保障竹笋及毛竹采伐供应链不断档与林地生态水土零扰动。`],
  ]
    .map(([t, body]) => `<div class="layer-node" style="cursor:default;"><div class="layer-name" style="color:var(--mint);margin-bottom:6px;">${t}</div><div class="layer-brief" style="line-height:1.6;">${body}</div></div>`)
    .join("");

  document.getElementById("btn-load-f120").addEventListener("click", () => {
    sbState.af = "Future120";
    sbState.payload = 120.0;
    sbState.d = 250;
    sbState.dh = 63;
    sbState.slope = 25;
    sbState.road = 160;
    sbState.weather = "dry";
    document.querySelectorAll("#sb-airframe-btns button").forEach((b) => b.classList.toggle("active", b.dataset.af === "Future120"));
    document.querySelectorAll("#sb-weather-btns button").forEach((b) => b.classList.toggle("active", b.dataset.weather === "dry"));
    document.getElementById("sl-payload").value = 120.0;
    document.getElementById("sl-d").value = 250;
    document.getElementById("sl-dh").value = 63;
    document.getElementById("sl-slope").value = 25;
    document.getElementById("sl-road").value = 160;
    activateTab("tab2");
    updateSandbox();
  });
}

function drawTab4Charts() {
  const cf = (V5_DATA.test4_distance_band_and_120kg || {}).counterfactual_120kg || {};
  const specs = [
    ["T100S_baseline_72kg", "T100S\n(72.7kg)", "#94a3b8"],
    ["T100S", "T100S\n(90kg)", "#38bdf8"],
    ["Future120_same_batt_215kwh", "F120\n(2.15kWh)", "#f59e0b"],
    ["Future120", "F120\n(2.80kWh)", "#10b981"],
  ];

  // Cost & Utilization Canvas
  const cvC = document.getElementById("cv-cf-cost");
  const infoC = prepCanvas(cvC);
  if (infoC) {
    const { ctx, w, h } = infoC;
    const mL = 48, mR = 46, mT = 36, mB = 42;
    const pw = w - mL - mR, ph = h - mT - mB;
    const cMax = 125, uMax = 3.5;

    ctx.fillStyle = "#0a101d"; ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = "#e2e8f0"; ctx.font = "bold 12px system-ui, sans-serif"; ctx.textAlign = "left";
    ctx.fillText("内生单位成本 (元/吨, 柱状) 与产能 (t/h, 折线)", 12, 18);

    for (let k = 0; k <= 4; k++) {
      const gy = mT + (k / 4) * ph;
      ctx.strokeStyle = "rgba(51,65,85,0.38)"; ctx.beginPath(); ctx.moveTo(mL, gy); ctx.lineTo(mL + pw, gy); ctx.stroke();
      ctx.fillStyle = "#94a3b8"; ctx.font = "10.5px system-ui, sans-serif"; ctx.textAlign = "right";
      ctx.fillText(`${fmt((1 - k / 4) * cMax, 0)}元`, mL - 5, gy + 4);
      ctx.fillStyle = "#fbbf24"; ctx.textAlign = "left";
      ctx.fillText(`${fmt((1 - k / 4) * uMax, 1)}t/h`, mL + pw + 5, gy + 4);
    }

    const step = pw / specs.length;
    const ptsU = [];
    specs.forEach(([k, lbl, col], i) => {
      const d = cf[k];
      if (!d) return;
      const gx = mL + (i + 0.5) * step;
      const bh = (d.c_uav_yuan_t / cMax) * ph;
      const bw = Math.min(48, step * 0.45);
      ctx.fillStyle = col;
      drawRoundedRect(ctx, gx - bw / 2, mT + ph - bh, bw, bh, 4);
      ctx.fill();
      ctx.fillStyle = "#f1f5f9"; ctx.font = "bold 11px system-ui, sans-serif"; ctx.textAlign = "center";
      ctx.fillText(`${fmt(d.c_uav_yuan_t, 1)}`, gx, mT + ph - bh - 5);
      lbl.split("\n").forEach((ln, li) => {
        ctx.fillStyle = "#cbd5e1"; ctx.font = "11px system-ui, sans-serif";
        ctx.fillText(ln, gx, h - 22 + li * 13);
      });
      ptsU.push([gx, mT + ph - (d.utilization_t_hr / uMax) * ph, d.utilization_t_hr]);
    });

    ctx.strokeStyle = "#fbbf24"; ctx.lineWidth = 2.4; ctx.beginPath();
    ptsU.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
    ctx.stroke();
    ptsU.forEach(([x, y, u]) => {
      ctx.fillStyle = "#fbbf24"; ctx.beginPath(); ctx.arc(x, y, 4.5, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#fde68a"; ctx.font = "bold 10.5px system-ui, sans-serif"; ctx.textAlign = "center";
      ctx.fillText(`${fmt(u, 2)} t/h`, x, y - 9);
    });
  }

  // Band Expansion Canvas
  const cvB = document.getElementById("cv-cf-band");
  const infoB = prepCanvas(cvB);
  if (infoB) {
    const { ctx, w, h } = infoB;
    const mL = 115, mR = 24, mT = 36, mB = 32;
    const pw = w - mL - mR, ph = h - mT - mB;
    const mx = (d) => mL + (clamp(d, 0, 1500) / 1500) * pw;

    ctx.fillStyle = "#0a101d"; ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = "#e2e8f0"; ctx.font = "bold 12px system-ui, sans-serif"; ctx.textAlign = "left";
    ctx.fillText("内生空间服务带外扩 [d_min, d_max] (25°坡, 距路160m)", 12, 18);

    for (let d = 0; d <= 1400; d += 200) {
      const gx = mx(d);
      ctx.strokeStyle = "rgba(51,65,85,0.38)"; ctx.beginPath(); ctx.moveTo(gx, mT); ctx.lineTo(gx, mT + ph); ctx.stroke();
      ctx.fillStyle = "#94a3b8"; ctx.font = "10.5px system-ui, sans-serif"; ctx.textAlign = "center";
      ctx.fillText(`${d}m`, gx, h - 10);
    }

    const rowH = ph / specs.length;
    specs.forEach(([k, lbl, col], i) => {
      const d = cf[k];
      if (!d) return;
      const cy = mT + (i + 0.5) * rowH;
      ctx.fillStyle = "#cbd5e1"; ctx.font = "bold 11px system-ui, sans-serif"; ctx.textAlign = "right";
      ctx.fillText(lbl.replace("\n", " "), mL - 8, cy + 4);
      ctx.fillStyle = "rgba(30, 41, 59, 0.7)";
      drawRoundedRect(ctx, mx(0), cy - 11, mx(1400) - mx(0), 22, 4);
      ctx.fill();
      if (d.d_min !== null && d.d_max !== null) {
        const bx0 = mx(d.d_min), bx1 = mx(d.d_max);
        ctx.fillStyle = col;
        drawRoundedRect(ctx, bx0, cy - 11, Math.max(6, bx1 - bx0), 22, 4);
        ctx.fill();
        ctx.fillStyle = "#080d19"; ctx.font = "bold 11px system-ui, sans-serif"; ctx.textAlign = "center";
        ctx.fillText(`[${fmt(d.d_min, 0)}, ${fmt(d.d_max, 0)}] m`, (bx0 + bx1) / 2, cy + 4);
      }
    });
  }
}

// =========================================================================
// Tab Controller & Boot
// =========================================================================
function activateTab(tabId) {
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === tabId));
  requestAnimationFrame(redrawActiveTab);
}

function redrawActiveTab() {
  if (document.getElementById("tab1").classList.contains("active")) {
    renderMjFrame();
  } else if (document.getElementById("tab2").classList.contains("active")) {
    if (sbState.lastCurSol) {
      drawBellmanPolicyChart(sbState.lastCurSol, ((V5_DATA.pay_regimes || {})[sbState.regime] || {}).theta || V5_DATA.theta_main);
      drawLapPmfChart(sbState.lastCurSol);
      drawCostBandChart(sbState.lastSweep, sbState.lastDMin, sbState.lastDMax);
    }
  } else if (document.getElementById("tab3").classList.contains("active")) {
    drawTab3Charts();
  } else if (document.getElementById("tab4").classList.contains("active")) {
    drawTab4Charts();
  }
}

document.querySelectorAll(".tab-btn").forEach((b) => {
  b.addEventListener("click", () => activateTab(b.dataset.tab));
});

let resizeTimer = null;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(redrawActiveTab, 80);
});

renderHeroAndKPIs();
initLayerFlow();
initMjPlayer();
initSandbox();
renderTab3Static();
renderTest2Section();
renderTab4();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build V5.0 self-contained interactive partner showcase HTML.")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS_PATH, help="Path to v5_results.json")
    parser.add_argument("--mujoco-demo", type=Path, default=None, help="Path to mujoco_closed_loop_bellman.json or smoke4.json")
    parser.add_argument("--scene-meta", type=Path, default=DEFAULT_SCENE_META, help="Path to case80505_v5/scene_meta.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_HTML, help="Output HTML file path")
    args = parser.parse_args()

    out_path, summary = build_showcase_html(
        results_path=args.results,
        mujoco_demo_path=args.mujoco_demo,
        output_path=args.output,
        scene_meta_path=args.scene_meta,
    )
    print(
        f"[V5 HTML] Built {out_path} ({summary['size_bytes']:,} bytes) from "
        f"results={summary['results_path']} + mujoco_demo={summary['mujoco_demo_path']} "
        f"({summary['n_laps_demo']} laps, {summary['n_telemetry']} telemetry frames)"
    )


if __name__ == "__main__":
    main()
