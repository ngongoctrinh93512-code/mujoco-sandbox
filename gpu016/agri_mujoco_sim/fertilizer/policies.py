"""Pluggable Spreading Policies & Lawnmower Route Generator (migrated from Mac s5/s6 + upgraded)."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import shapely
from shapely.geometry import LineString, box


def generate_lawnmower_route(
    scene,
    swath_m: float = 8.0,
    height_m: float = 3.0,
    margin_m: float = 0.0,
    axis: str = 'y',
) -> List[Dict[str, Any]]:
    """Generate parallel back-and-forth pass + headland-turn waypoints over scene crop_geom."""
    minx, miny, maxx, maxy = scene.crop_geom.bounds
    waypoints: List[Dict[str, Any]] = []
    waypoints.append({'xyz': np.array([scene.home_xyz[0], scene.home_xyz[1], height_m], dtype=np.float64), 'kind': 'takeoff'})

    if axis == 'y':
        xs = np.arange(minx + 0.5 * swath_m + margin_m, maxx - 0.5 * swath_m - margin_m + 1e-6, swath_m)
        if len(xs) == 0:
            xs = np.array([0.5 * (minx + maxx)])
        direction = 1
        for x in xs:
            line = LineString([(float(x), miny - 2.0), (float(x), maxy + 2.0)])
            inter = line.intersection(scene.crop_geom)
            if inter.is_empty:
                continue
            b = inter.bounds
            y_start, y_end = (b[1], b[3]) if direction == 1 else (b[3], b[1])
            # Approach / headland turn point
            waypoints.append({'xyz': np.array([float(x), float(y_start), height_m], dtype=np.float64), 'kind': 'turn'})
            waypoints.append({'xyz': np.array([float(x), float(y_end), height_m], dtype=np.float64), 'kind': 'pass'})
            direction *= -1
    else:
        ys = np.arange(miny + 0.5 * swath_m + margin_m, maxy - 0.5 * swath_m - margin_m + 1e-6, swath_m)
        if len(ys) == 0:
            ys = np.array([0.5 * (miny + maxy)])
        direction = 1
        for y in ys:
            line = LineString([(minx - 2.0, float(y)), (maxx + 2.0, float(y))])
            inter = line.intersection(scene.crop_geom)
            if inter.is_empty:
                continue
            b = inter.bounds
            x_start, x_end = (b[0], b[2]) if direction == 1 else (b[2], b[0])
            waypoints.append({'xyz': np.array([float(x_start), float(y), height_m], dtype=np.float64), 'kind': 'turn'})
            waypoints.append({'xyz': np.array([float(x_end), float(y), height_m], dtype=np.float64), 'kind': 'pass'})
            direction *= -1

    waypoints.append({'xyz': np.array([scene.home_xyz[0], scene.home_xyz[1], height_m], dtype=np.float64), 'kind': 'rth'})
    return waypoints


class BaseSpreadPolicy:
    """Base interface matching Zhushan BasePilotPolicy philosophy."""
    name: str = 'base'

    def reset(self, scene, env_info: Dict[str, Any]) -> None:
        pass

    def act(self, obs_dict: Dict[str, Any]) -> np.ndarray:
        """Return 4D action [v_scale(0..1), alt_delta(-1..1), flow_ratio(0..1), disc_rpm_ratio(0..1)]."""
        raise NotImplementedError


class UniformSpreadPolicy(BaseSpreadPolicy):
    """Standard DJI Agras constant-RPM, speed-linked pass spreading (shuts off on turns only)."""
    name: str = 'dji_uniform'

    def __init__(self, target_kg_per_mu: float = 20.0, swath_m: float = 8.0, disc_rpm_ratio: float = 0.78) -> None:
        self.target_kg_per_mu = float(target_kg_per_mu)
        self.swath_m = float(swath_m)
        self.disc_rpm_ratio = float(disc_rpm_ratio)

    def act(self, obs_dict: Dict[str, Any]) -> np.ndarray:
        seg_kind = obs_dict.get('seg_kind', 'pass')
        vxy = float(obs_dict.get('vxy_ms', 6.0))
        max_rate = float(obs_dict.get('max_rate_kg_s', 6.67))
        if seg_kind == 'pass':
            # Speed-linked target flow: q (kg/s) = (dose_kg_mu / 666.67) * swath_m * vxy
            q_des = (self.target_kg_per_mu / 666.6667) * self.swath_m * max(vxy, 1.0)
            flow_ratio = float(np.clip(q_des / max(max_rate, 0.1), 0.0, 1.0))
            return np.array([0.5, 0.0, flow_ratio, self.disc_rpm_ratio], dtype=np.float32)
        return np.array([0.5, 0.0, 0.0, self.disc_rpm_ratio], dtype=np.float32)


class BundAwarePredictivePolicy(BaseSpreadPolicy):
    """Predictive Bund-Avoidance Gate + Variable-RPM Policy (migrated & upgraded from Mac s5/boundary_control.py).

    Enhancements over static geometric rule:
      1. Predicts landing center shifted by UAV velocity * t_fall + wind drift + feed-lag lead (tau_fall).
      2. Dynamically shrinks centrifugal disc RPM (e.g. 1100 -> 600 rpm) when approaching a bund or
         crop edge so the spread radius contracts inside the paddy strip instead of spilling onto bunds!
      3. Cuts auger feed early when predicted footprint intersects bund or exits crop geometry.
    """
    name: str = 'bund_aware_predictive'

    def __init__(self, target_kg_per_mu: float = 20.0, swath_m: float = 8.0, safety_margin_m: float = 0.5) -> None:
        self.target_kg_per_mu = float(target_kg_per_mu)
        self.swath_m = float(swath_m)
        self.safety_margin_m = float(safety_margin_m)

    def act(self, obs_dict: Dict[str, Any]) -> np.ndarray:
        seg_kind = obs_dict.get('seg_kind', 'pass')
        if seg_kind != 'pass':
            return np.array([0.5, 0.0, 0.0, 0.45], dtype=np.float32)

        d_bund = float(obs_dict.get('pred_dist_to_bund_m', 20.0))
        in_crop = bool(obs_dict.get('pred_in_crop', True))
        vxy = float(obs_dict.get('vxy_ms', 6.0))
        max_rate = float(obs_dict.get('max_rate_kg_s', 6.67))

        # Approximate spread half-width scales roughly linearly with disc RPM (400rpm -> ~2.6m, 1100rpm -> ~6.0m)
        half_w_full = 0.5 * self.swath_m + self.safety_margin_m
        if (not in_crop) or d_bund < 2.2:
            # Close feed to avoid bund waste
            return np.array([0.5, 0.0, 0.0, 0.25], dtype=np.float32)

        if d_bund < half_w_full:
            # Near bund buffer zone: shrink disc RPM proportionally to keep granules inside crop!
            frac = float(np.clip((d_bund - 2.0) / max(half_w_full - 2.0, 0.5), 0.0, 1.0))
            rpm_ratio = 0.20 + 0.58 * frac   # smoothly scales from ~580 rpm to 1100 rpm
            eff_swath = max(3.5, 2.0 * d_bund)
            q_des = (self.target_kg_per_mu / 666.6667) * eff_swath * max(vxy, 1.0)
        else:
            rpm_ratio = 0.78                 # ~1100 rpm nominal
            q_des = (self.target_kg_per_mu / 666.6667) * self.swath_m * max(vxy, 1.0)

        flow_ratio = float(np.clip(q_des / max(max_rate, 0.1), 0.0, 1.0))
        return np.array([0.5, 0.0, flow_ratio, rpm_ratio], dtype=np.float32)
