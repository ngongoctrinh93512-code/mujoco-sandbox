"""Physical runner. The V4 entry point reads one explicit scenario."""
from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import multiprocessing as mp

import mujoco
import numpy as np
import pandas as pd

from contracts.schema import MJCF_NAMES, SimConfig
from src.terrain import TerrainQuery, build_case80505_scene, build_scene_from_endpoints
from src.physics import build_world_mjcf, WindField, PropulsionBatteryModel
from src.control import MissionRunner
ROOT = Path("/data/bamboo_mujoco_sim")
SCENES_V2_DIR = ROOT / "assets" / "scenes" / "v2_tracks"
CASE80505_DIR = ROOT / "assets" / "scenes" / "case80505"
OUT_DIR = ROOT / "outputs"
CRITERIA_YAML = ROOT / "contracts" / "acceptance_criteria.yaml"


def _verify_scene_raycast(scene_dir: Path, scene_meta: Dict[str, Any], n_samples: int = 16) -> float:
    """Measure max |mj_ray_z - TerrainQuery.get_elevation| across pads and random XY."""
    xml_path = scene_dir / "terrain.xml"
    meta_path = scene_dir / "scene_meta.json"
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    tq = TerrainQuery(meta_path)
    tgid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, MJCF_NAMES["terrain_geom"])

    rng = np.random.default_rng(123)
    x_min, x_max = float(scene_meta["x_min"]) + 10.0, float(scene_meta["x_max"]) - 10.0
    y_min, y_max = float(scene_meta["y_min"]) + 10.0, float(scene_meta["y_max"]) - 10.0
    pts = [
        (float(scene_meta["pad_A"][0]), float(scene_meta["pad_A"][1])),
        (float(scene_meta["pad_B"][0]), float(scene_meta["pad_B"][1])),
    ]
    for _ in range(n_samples):
        pts.append((float(rng.uniform(x_min, x_max)), float(rng.uniform(y_min, y_max))))

    vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    gg = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    gid = np.zeros(1, dtype=np.int32)
    max_err = 0.0
    for x, y in pts:
        z_tq = tq.get_elevation(x, y)
        z_start = float(scene_meta["z_span"]) + 500.0
        dist = float(mujoco.mj_ray(m, d, np.array([x, y, z_start]), vec, gg, 1, -1, gid))
        if dist < 0.0: raise RuntimeError("DEM ray miss")
        if dist >= 0.0:
            z_hit = z_start - dist
            max_err = max(max_err, abs(z_hit - z_tq))
    return float(max_err)


def _build_one_scene_worker(route: Dict[str, Any]) -> Tuple[str, float]:
    rid = str(route.get("record_id") or route.get("scene_id"))
    sdir = SCENES_V2_DIR / rid
    meta_path = sdir / "scene_meta.json"
    xml_path = sdir / "terrain.xml"
    if meta_path.exists() and xml_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    else:
        meta = build_scene_from_endpoints(
            lonA=float(route["base_lon"]),
            latA=float(route["base_lat"]),
            lonB=float(route["far_lon"]),
            latB=float(route["far_lat"]),
            scene_id=rid,
            out_dir=sdir,
            pad_m=220.0,
            grid_step_m=5.0,
        )
    max_err = _verify_scene_raycast(sdir, meta, n_samples=12)
    return rid, max_err


def prebuild_v2_scenes(routes_df: pd.DataFrame, n_workers: int = 48) -> Dict[str, Any]:
    """Prebuild FABDEM+S2 MuJoCo scenes for all benchmark tracks in parallel."""
    SCENES_V2_DIR.mkdir(parents=True, exist_ok=True)
    records = routes_df[["record_id", "base_lon", "base_lat", "far_lon", "far_lat"]].to_dict("records")
    t0 = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=min(n_workers, len(records))) as pool:
        res = pool.map(_build_one_scene_worker, records)
    max_ray_err = max(r[1] for r in res) if res else 0.0
    mean_ray_err = float(np.mean([r[1] for r in res])) if res else 0.0
    return {
        "n_scenes": len(res),
        "ray_elevation_err_max_m": round(max_ray_err, 4),
        "ray_elevation_err_mean_m": round(mean_ray_err, 4),
        "elapsed_s": round(time.time() - t0, 2),
    }


def _to_wp_list(arr: Any) -> Optional[List[List[float]]]:
    if arr is None:
        return None
    if isinstance(arr, np.ndarray):
        if arr.size == 0:
            return None
        return [[float(r[0]), float(r[1])] for r in arr]
    if isinstance(arr, (list, tuple)) and len(arr) >= 2:
        return [[float(r[0]), float(r[1])] for r in arr]
    return None


def run_single_mujoco_route(route: Dict[str, Any], cfg_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Run one full closed-loop MuJoCo simulation for a route + config dict."""
    from contracts.airframes import profile
    name = route.get("model", cfg_dict.get("model"))
    if "model" in route and "model" in cfg_dict and name != cfg_dict["model"]:
        raise ValueError("Conflicting aircraft labels")
    air = profile(name) if "model" in route or "model" in cfg_dict else None
    if air is None and cfg_dict.get("legacy_v4") is not True:
        raise ValueError("A model is required for V4.1")
    if air:
        if "m_uav_kg" in cfg_dict or "battery_Wh" in cfg_dict:
            raise ValueError("Mass and battery come from the aircraft profile")
        cfg_dict = dict(cfg_dict, m_uav_kg=air.empty_kg)
        cfg_dict.setdefault("sling_length_m", air.sling_m)
        if not 10 <= cfg_dict["sling_length_m"] <= 15:
            raise ValueError("Sling outside documented range")
    rid = str(route.get("record_id") or route.get("scene_id"))
    if cfg_dict.get("scene_dir"):
        sdir = Path(cfg_dict["scene_dir"])
    elif rid == "case80505":
        sdir = CASE80505_DIR
    else:
        sdir = SCENES_V2_DIR / rid
        if not (sdir / "scene_meta.json").exists():
            build_scene_from_endpoints(
                lonA=float(route["base_lon"]),
                latA=float(route["base_lat"]),
                lonB=float(route["far_lon"]),
                latB=float(route["far_lat"]),
                scene_id=rid,
                out_dir=sdir,
                pad_m=220.0,
                grid_step_m=5.0,
            )

    with open(sdir / "scene_meta.json", "r", encoding="utf-8") as f:
        scene_meta = json.load(f)
    tq = TerrainQuery(sdir / "scene_meta.json")

    # Determine payload and wind
    if "m_payload_kg" in cfg_dict and cfg_dict["m_payload_kg"] is not None:
        m_payload = float(cfg_dict["m_payload_kg"])
    elif "payload_per_lap_kg" in route and route["payload_per_lap_kg"] is not None:
        m_payload = float(route["payload_per_lap_kg"])
    else:
        m_payload = 70.4

    if "wind_speed_ms" in cfg_dict and cfg_dict["wind_speed_ms"] is not None:
        wind_ms = float(cfg_dict["wind_speed_ms"])
    elif "wind_ms" in route and route["wind_ms"] is not None and np.isfinite(float(route["wind_ms"])):
        wind_ms = float(route["wind_ms"])
    else:
        wind_ms = 1.5

    gust_ms = float(cfg_dict.get("gust_amp_ms", min(2.0, 0.25 * wind_ms)))
    d_m = float(route.get("d_m", route.get("range_m", 250.0)))
    laps = cfg_dict.get("mission_laps", 1)
    if isinstance(laps, bool) or not isinstance(laps, (int, np.integer)) or laps < 1:
        raise ValueError("mission_laps must be a positive integer")
    laps = int(laps)
    max_t = float(cfg_dict.get("max_time_s", laps * max(260.0, 140.0 + 2.0 * d_m / 6.0)))

    cfg = SimConfig(
        m_uav_kg=float(cfg_dict.get("m_uav_kg", 78.0)),
        m_payload_kg=m_payload,
        sling_length_m=float(cfg_dict.get("sling_length_m", 12.0)),
        sling_segments=int(cfg_dict.get("sling_segments", 8)),
        control_mode=str(cfg_dict.get("control_mode", "anti_swing")),
        wind_speed_ms=wind_ms,
        wind_dir_deg=float(cfg_dict.get("wind_dir_deg", 90.0)),
        gust_amp_ms=gust_ms,
        cruise_speed_ms=float(cfg_dict.get("cruise_speed_ms", 11.98)),
        cruise_clearance_m=float(cfg_dict.get("cruise_clearance_m", 17.5)),
        dt=float(cfg_dict.get("dt", 0.002)),
        hook_dwell_s=float(cfg_dict.get("hook_dwell_s", 5.5)),
        release_dwell_s=float(cfg_dict.get("release_dwell_s", 4.5)),
        max_time_s=max_t,
        telemetry_hz=float(cfg_dict.get("telemetry_hz", 20.0)),
        seed=int(cfg_dict.get("seed", 42)),
    )

    cfg.aircraft = name
    cfg.start_pct = float(cfg_dict.get("start_pct", 100.))
    cfg.reserve_pct = float(cfg_dict.get("reserve_pct", 10.))
    if not 0 <= cfg.reserve_pct < cfg.start_pct <= 100:
        raise ValueError("Invalid starting charge / reserve")
    if air and (not np.isfinite(m_payload) or m_payload <= 0 or not 0 < cfg.cruise_speed_ms <= 13.8):
        raise ValueError("Invalid payload or target speed")
    tmp_xml = f"/tmp/bmj_{os.getpid()}_{uuid.uuid4().hex[:8]}.xml"
    try:
        build_world_mjcf(str(sdir / "terrain.xml"), scene_meta, cfg, tmp_xml)
        m = mujoco.MjModel.from_xml_path(tmp_xml)
    finally:
        if os.path.exists(tmp_xml):
            os.remove(tmp_xml)

    d = mujoco.MjData(m)
    wf = WindField(wind_speed_ms=cfg.wind_speed_ms, wind_dir_deg=cfg.wind_dir_deg, gust_amp_ms=cfg.gust_amp_ms, seed=cfg.seed)
    pb = PropulsionBatteryModel(cfg)

    wp_b = None if cfg_dict.get("ignore_kml_waypoints") else _to_wp_list(route.get("waypoints_to_B"))
    wp_a = None if cfg_dict.get("ignore_kml_waypoints") else _to_wp_list(route.get("waypoints_to_A"))

    runner = cfg_dict.get('runner_cls', MissionRunner)(
        m, d, scene_meta, cfg,
        terrain_query=tq,
        wind_field=wf,
        propulsion=pb,
        waypoints_to_B=wp_b,
        waypoints_to_A=wp_a,
    )
    res = runner.run(mission_laps=laps)

    out = asdict(res)
    out.update(runner.accounting)
    out["scene_id"] = rid
    if air:
        # A quotient conditional on the observed lap count is not a capacity forecast.
        out["laps_per_battery"] = None
        out["airframe"] = air.audit(m_payload, runner.m_unloaded_kg-air.empty_kg)
        out["sim_config"] = asdict(cfg)
        out["model"] = name
        out["end_pct_unclipped"] = cfg.start_pct-res.total_energy_Wh*100/air.Wh
    # Compute dynamic swing amplitude around slow aerodynamic equilibrium for diagnostic
    if res.telemetry:
        loaded_sw = [p["swing_deg"] for p in res.telemetry if p["phase"] in ("CLIMB_CRUISE_TO_A", "SETTLE_RELEASE_A")]
        out["loaded_rms_swing_deg"] = float(np.sqrt(np.mean(np.square(loaded_sw)))) if loaded_sw else 0.0
    if not cfg_dict.get("keep_telemetry", False):
        if res.telemetry:
            out["sim_xy"] = [[p["uav_pos"][0], p["uav_pos"][1]] for p in res.telemetry]
        out.pop("telemetry", None)
    return out


if __name__ == "__main__":
    from experiment.scenario import main
    main()
