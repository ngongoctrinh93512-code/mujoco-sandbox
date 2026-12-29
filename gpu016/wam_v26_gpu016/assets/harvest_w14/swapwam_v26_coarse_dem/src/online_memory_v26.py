"""Pure-Onboard Updatable Online Memory (M_geo + M_ep) for Swap-WAM v2.6.

Strictly inference/bridge-side zero-leakage online memory layer:
  - NO environment edits (zhushan_env/env_gym.py stays 100% untouched).
  - NO base-model retraining required.
  - ZERO 1 m canopy CHM queries (`_effective_canopy_h` / `get_canopy_height` NEVER called).

Architecture:
  1) `OnlineGeoSurfaceMap` (M_geo):
     - Sparse 5 m x 5 m centered local corridor grid keyed by `(ix, iy)`.
     - Initialized empty on Battery #1 Lap #1; unflown cells ALWAYS return the public
       30 m coarse bare-earth DEM (`fallback_dem_z`) bit-for-bit untouched.
     - During flight, ingests strictly causal 5 Hz downward mmWave radar + RTK `(uav_x, uav_y, uav_z)`:
         `surf_z_obs = uav_z - radar_obs_m`  (ONLY when `radar_locked=True` and valid!).
     - Maintains conservative upper-envelope EMA + recency confidence ONLY on overflown cells.
     - Persists across laps and consecutive batteries on the same mountain (Sortie 1 -> 2 -> 3 -> 4 -> 5).
     - **Drift-Triggered Local Forgetting**: monitors real-time innovation residual
       `|surf_z_obs - M_geo(x, y)|` (plus sling `q_std` gust/swing anomalies). When
       `|residual| > 6.0 m` (or `> 4.0 m` with `q_std > 8.5 kg`) persists for `>= 3`
       radar ticks (e.g., Sortie #4 unannounced `+25 m XY / +20 m Z` anchor drift),
       immediately decays affected corridor confidence and triggers `M_ep` trust attenuation
       so the planner switches back to fresh WAM visual exploration and rapidly re-maps the
       drifted corridor for Sortie #5 self-healing.

  2) `OnlineEpisodicLedger` (M_ep):
     - Per-corridor EMA ledger tracking strictly onboard completed-lap outcomes:
       `min_clearance_m` (onboard radar min clearance), `loaded_q_std_kg`,
       `overload_putdown_rate`, `wh_per_kg`, and `safe_pass_ema`.
     - Computes a bounded risk/efficiency prior `delta_score_mem(candidate)` added cleanly
       to WAM's future-latent score during candidate selection (and automatically attenuated
       when drift-forgetting triggers).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

DEFAULT_CELL_SIZE_M = 5.0
RADAR_MIN_VALID_M = 0.5
RADAR_MAX_VALID_M = 58.8
VALID_INGEST_PHASES = (
    "TAKEOFF_A",
    "RECLIMB_A",
    "CRUISE_TO_B",
    "LIFT_OFF_B",
    "CLIMB_CRUISE_TO_A",
)


@dataclass
class GeoCell:
    """Single 5 m x 5 m overflown corridor surface cell in M_geo."""

    z_upper_m: float
    z_ema_m: float
    confidence: float
    obs_count: int
    last_sortie_idx: int
    last_t_s: float
    drift_forgets: int = 0


@dataclass
class EpisodicCorridorStats:
    """Per-corridor onboard EMA ledger entry in M_ep."""

    min_clearance_ema_m: float = 12.0
    loaded_q_std_ema_kg: float = 3.0
    overload_putdown_rate_ema: float = 0.0
    wh_per_kg_ema: float = 5.0
    safe_pass_ema: float = 0.5
    visits: float = 0.0
    last_sortie_idx: int = 0


class OnlineGeoSurfaceMap:
    """M_geo: Pure-onboard 5 Hz radar + RTK corridor surface elevation map with drift forgetting."""

    def __init__(
        self,
        *,
        cell_size_m: float = DEFAULT_CELL_SIZE_M,
        alpha_up: float = 0.65,
        alpha_down: float = 0.12,
        drift_residual_thresh_m: float = 6.0,
        drift_gust_residual_thresh_m: float = 4.0,
        drift_q_std_thresh_kg: float = 8.5,
        drift_min_ticks: int = 3,
        forget_radius_m: float = 90.0,
        forget_conf_decay: float = 0.15,
    ) -> None:
        self.cell_size_m = float(cell_size_m)
        self.alpha_up = float(alpha_up)
        self.alpha_down = float(alpha_down)
        self.drift_residual_thresh_m = float(drift_residual_thresh_m)
        self.drift_gust_residual_thresh_m = float(drift_gust_residual_thresh_m)
        self.drift_q_std_thresh_kg = float(drift_q_std_thresh_kg)
        self.drift_min_ticks = int(drift_min_ticks)
        self.forget_radius_m = float(forget_radius_m)
        self.forget_conf_decay = float(forget_conf_decay)

        self.cells: Dict[Tuple[int, int], GeoCell] = {}
        self.total_radar_updates: int = 0
        self.total_unlocked_skipped: int = 0
        self.drift_events: List[Dict[str, Any]] = []
        self._last_epoch_key: Optional[Tuple[int, int]] = None
        self._consecutive_drift_ticks: int = 0
        self._drift_cooldown_ticks: int = 0
        self._current_sortie_idx: int = 1

    def cell_key(self, x: float, y: float) -> Tuple[int, int]:
        """Centered 5 m x 5 m bin so nominal centerline y=0 maps cleanly to iy=0 ([-2.5, +2.5) m)."""
        cs = self.cell_size_m
        ix = int(math.floor((float(x) + 0.5 * cs) / cs))
        iy = int(math.floor((float(y) + 0.5 * cs) / cs))
        return ix, iy

    def cell_center(self, ix: int, iy: int) -> Tuple[float, float]:
        return float(ix) * self.cell_size_m, float(iy) * self.cell_size_m

    def begin_sortie(self, sortie_idx: int) -> None:
        """Start a new battery sortie while retaining previously learned M_geo cells."""
        self._current_sortie_idx = int(sortie_idx)
        self._last_epoch_key = None
        self._consecutive_drift_ticks = 0
        self._drift_cooldown_ticks = 0

    def reset(self) -> None:
        self.cells.clear()
        self.total_radar_updates = 0
        self.total_unlocked_skipped = 0
        self.drift_events.clear()
        self._last_epoch_key = None
        self._consecutive_drift_ticks = 0
        self._drift_cooldown_ticks = 0
        self._current_sortie_idx = 1

    def has_cell(self, x: float, y: float) -> bool:
        k = self.cell_key(x, y)
        c = self.cells.get(k)
        return c is not None and c.confidence >= 0.05

    def query_surface_z(self, x: float, y: float, fallback_dem_z: float) -> float:
        """Query corridor surface elevation at (x, y).

        STRICT INVARIANT:
          - If cell (x, y) was NEVER overflown (or confidence < 0.05 after forgetting),
            returns `float(fallback_dem_z)` BIT-FOR-BIT UNCHANGED!
          - NEVER queries any canopy CHM or simulator terrain oracle.
        """
        dem_z = float(fallback_dem_z)
        cell = self.cells.get(self.cell_key(x, y))
        if cell is None or cell.confidence < 0.05:
            return dem_z
        conf = float(np.clip(cell.confidence, 0.0, 1.0))
        z_blend = conf * float(cell.z_upper_m) + (1.0 - conf) * dem_z
        return float(max(dem_z, z_blend))

    def trigger_local_forgetting(
        self,
        *,
        center_x: float,
        center_y: float,
        surf_z_obs: float,
        residual_m: float,
        q_std_2s_kg: float,
        t_s: float,
        sortie_idx: int,
    ) -> int:
        """Decay stale corridor cells near (center_x, center_y) and along affected prior cells."""
        decayed = 0
        rad = self.forget_radius_m
        for (ix, iy), cell in self.cells.items():
            # Only decay cells established in earlier sorties or outside the brand-new observation
            cx, cy = self.cell_center(ix, iy)
            dist = math.hypot(cx - center_x, cy - center_y)
            if dist <= rad or cell.last_sortie_idx < sortie_idx:
                scale = self.forget_conf_decay if dist <= rad else min(0.35, self.forget_conf_decay * 2.0)
                cell.confidence = float(cell.confidence * scale)
                cell.obs_count = min(cell.obs_count, 1)
                cell.drift_forgets += 1
                decayed += 1

        # Re-anchor the current cell immediately to the fresh post-drift radar measurement
        cur_k = self.cell_key(center_x, center_y)
        self.cells[cur_k] = GeoCell(
            z_upper_m=float(surf_z_obs),
            z_ema_m=float(surf_z_obs),
            confidence=0.55,
            obs_count=1,
            last_sortie_idx=int(sortie_idx),
            last_t_s=float(t_s),
            drift_forgets=1,
        )

        self.drift_events.append(
            {
                "sortie_idx": int(sortie_idx),
                "t_s": round(float(t_s), 2),
                "uav_xy": [round(float(center_x), 2), round(float(center_y), 2)],
                "surf_z_obs_m": round(float(surf_z_obs), 2),
                "residual_m": round(float(residual_m), 2),
                "q_std_2s_kg": round(float(q_std_2s_kg), 2),
                "cells_decayed": int(decayed),
            }
        )
        self._consecutive_drift_ticks = 0
        self._drift_cooldown_ticks = 15  # 3.0 s cooldown at 5 Hz before re-triggering
        return decayed

    def ingest_radar_tick(
        self,
        *,
        t_s: float,
        uav_pos: Any,
        radar_obs_m: float,
        radar_locked: bool,
        phase: str = "",
        q_std_2s_kg: float = 0.0,
        sortie_idx: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Ingest one strictly causal onboard 5 Hz radar + RTK measurement."""
        s_idx = self._current_sortie_idx if sortie_idx is None else int(sortie_idx)
        epoch = int((float(t_s) + 1e-8) * 5.0)
        epoch_key = (s_idx, epoch)
        if self._last_epoch_key == epoch_key:
            return {"updated": False, "reason": "dup_epoch", "drift_triggered": False, "residual_m": 0.0}
        self._last_epoch_key = epoch_key

        if phase and phase not in VALID_INGEST_PHASES:
            return {"updated": False, "reason": "phase_skip", "drift_triggered": False, "residual_m": 0.0}

        if not bool(radar_locked):
            self.total_unlocked_skipped += 1
            return {"updated": False, "reason": "radar_unlocked", "drift_triggered": False, "residual_m": 0.0}

        r_m = float(radar_obs_m)
        if (not math.isfinite(r_m)) or r_m < RADAR_MIN_VALID_M or r_m > RADAR_MAX_VALID_M:
            self.total_unlocked_skipped += 1
            return {"updated": False, "reason": "radar_out_of_range", "drift_triggered": False, "residual_m": 0.0}

        pos = np.asarray(uav_pos, dtype=np.float64).ravel()
        if pos.size < 3 or not np.isfinite(pos[:3]).all():
            return {"updated": False, "reason": "invalid_rtk", "drift_triggered": False, "residual_m": 0.0}

        ux, uy, uz = float(pos[0]), float(pos[1]), float(pos[2])
        surf_z_obs = uz - r_m
        key = self.cell_key(ux, uy)
        existing = self.cells.get(key)

        if self._drift_cooldown_ticks > 0:
            self._drift_cooldown_ticks -= 1

        residual_m = 0.0
        drift_triggered = False

        if existing is not None and existing.obs_count >= 2 and existing.confidence >= 0.40:
            residual_m = abs(surf_z_obs - float(existing.z_upper_m))
            is_anom = (residual_m > self.drift_residual_thresh_m) or (
                residual_m > self.drift_gust_residual_thresh_m and float(q_std_2s_kg) > self.drift_q_std_thresh_kg
            )
            if is_anom:
                self._consecutive_drift_ticks += 1
            else:
                self._consecutive_drift_ticks = max(0, self._consecutive_drift_ticks - 1)

            if self._consecutive_drift_ticks >= self.drift_min_ticks and self._drift_cooldown_ticks == 0:
                self.trigger_local_forgetting(
                    center_x=ux,
                    center_y=uy,
                    surf_z_obs=surf_z_obs,
                    residual_m=residual_m,
                    q_std_2s_kg=float(q_std_2s_kg),
                    t_s=float(t_s),
                    sortie_idx=s_idx,
                )
                drift_triggered = True
                self.total_radar_updates += 1
                return {
                    "updated": True,
                    "cell": key,
                    "surf_z_obs": surf_z_obs,
                    "drift_triggered": True,
                    "residual_m": residual_m,
                }
            if is_anom:
                # Hold unconfirmed single/double-tick outlier so radar glitches never corrupt M_geo before drift confirmation!
                return {
                    "updated": False,
                    "reason": "anomaly_pending_confirm",
                    "cell": key,
                    "surf_z_obs": surf_z_obs,
                    "drift_triggered": False,
                    "residual_m": residual_m,
                }
        else:
            # Unestablished or decayed cell: decay drift streak gently
            self._consecutive_drift_ticks = max(0, self._consecutive_drift_ticks - 1)

        if existing is None or existing.confidence < 0.10:
            self.cells[key] = GeoCell(
                z_upper_m=float(surf_z_obs),
                z_ema_m=float(surf_z_obs),
                confidence=0.55,
                obs_count=1,
                last_sortie_idx=s_idx,
                last_t_s=float(t_s),
                drift_forgets=existing.drift_forgets if existing is not None else 0,
            )
        else:
            if surf_z_obs >= existing.z_upper_m:
                existing.z_upper_m = (1.0 - self.alpha_up) * existing.z_upper_m + self.alpha_up * surf_z_obs
            else:
                existing.z_upper_m = (1.0 - self.alpha_down) * existing.z_upper_m + self.alpha_down * surf_z_obs
            existing.z_ema_m = 0.70 * existing.z_ema_m + 0.30 * surf_z_obs
            existing.confidence = float(min(1.0, existing.confidence + 0.15))
            existing.obs_count += 1
            existing.last_sortie_idx = s_idx
            existing.last_t_s = float(t_s)

        self.total_radar_updates += 1
        return {
            "updated": True,
            "cell": key,
            "surf_z_obs": surf_z_obs,
            "drift_triggered": drift_triggered,
            "residual_m": residual_m,
        }


class OnlineEpisodicLedger:
    """M_ep: Per-candidate-corridor EMA risk & energy ledger with drift trust attenuation."""

    def __init__(self, *, ema_alpha: float = 0.40) -> None:
        self.ema_alpha = float(ema_alpha)
        self.corridors: Dict[str, EpisodicCorridorStats] = {}
        self.trust_scale: float = 1.0
        self.total_laps_recorded: int = 0
        self.drift_attenuations: int = 0

    def reset(self) -> None:
        self.corridors.clear()
        self.trust_scale = 1.0
        self.total_laps_recorded = 0
        self.drift_attenuations = 0

    @staticmethod
    def corridor_key_for_candidate(candidate: Dict[str, Any]) -> str:
        if candidate.get("corridor_key"):
            return str(candidate["corridor_key"])
        if candidate.get("action_type") == "swap_battery":
            return "swap_battery"
        off = float(candidate.get("offset", 0.0))
        lat_bin = int(round(off / 2.0) * 2)
        h_mean = float(candidate.get("height", 21.5))
        h_bin = int(round(h_mean / 3.0) * 3)
        return f"lat{lat_bin:+d}_h{h_bin}"

    def on_drift_forgetting(self, *, trust_decay: float = 0.20, visit_decay: float = 0.25) -> None:
        """Immediately attenuate episodic priors upon M_geo drift detection."""
        self.trust_scale = float(max(0.05, self.trust_scale * float(trust_decay)))
        for st in self.corridors.values():
            st.visits = float(st.visits * float(visit_decay))
        self.drift_attenuations += 1

    def record_lap_outcome(
        self,
        candidate: Dict[str, Any],
        *,
        min_radar_clr_m: float,
        loaded_q_std_kg: float,
        overload_putdown: bool,
        lap_energy_wh: float,
        payload_kg: float,
        safe_lap: bool,
        sortie_idx: int = 1,
    ) -> None:
        """Update per-corridor EMA strictly from completed-lap onboard metrics."""
        ck = self.corridor_key_for_candidate(candidate)
        wh_per_kg = float(lap_energy_wh) / max(float(payload_kg), 1.0)
        ov_val = 1.0 if bool(overload_putdown) else 0.0
        sp_val = 1.0 if bool(safe_lap) else 0.0
        clr_val = float(max(0.0, min_radar_clr_m))
        q_val = float(max(0.0, loaded_q_std_kg))

        if ck not in self.corridors or self.corridors[ck].visits < 0.3:
            self.corridors[ck] = EpisodicCorridorStats(
                min_clearance_ema_m=clr_val,
                loaded_q_std_ema_kg=q_val,
                overload_putdown_rate_ema=ov_val,
                wh_per_kg_ema=wh_per_kg,
                safe_pass_ema=sp_val,
                visits=1.0,
                last_sortie_idx=int(sortie_idx),
            )
        else:
            st = self.corridors[ck]
            a = self.ema_alpha
            st.min_clearance_ema_m = (1.0 - a) * st.min_clearance_ema_m + a * clr_val
            st.loaded_q_std_ema_kg = (1.0 - a) * st.loaded_q_std_ema_kg + a * q_val
            st.overload_putdown_rate_ema = (1.0 - a) * st.overload_putdown_rate_ema + a * ov_val
            st.wh_per_kg_ema = (1.0 - a) * st.wh_per_kg_ema + a * wh_per_kg
            st.safe_pass_ema = (1.0 - a) * st.safe_pass_ema + a * sp_val
            st.visits += 1.0
            st.last_sortie_idx = int(sortie_idx)

        self.total_laps_recorded += 1
        # Post-drift recovery: rebuild trust smoothly as new laps complete cleanly
        if safe_lap:
            self.trust_scale = float(min(1.0, self.trust_scale + 0.35))

    def score_candidate_prior(self, candidate: Dict[str, Any]) -> float:
        """Compute bounded online risk/efficiency bonus/penalty prior `delta_score_mem`."""
        if candidate.get("action_type") == "swap_battery":
            return 0.0
        ck = self.corridor_key_for_candidate(candidate)
        st = self.corridors.get(ck)
        if st is None or st.visits <= 1e-6:
            return 0.0

        maturity = float(min(1.0, st.visits / 2.0))
        weight = self.trust_scale * maturity

        safe_term = 0.18 * (st.safe_pass_ema - 0.5)
        clr_term = 0.08 * float(np.clip((st.min_clearance_ema_m - 6.0) / 8.0, -1.0, 0.5))
        swing_term = -0.08 * float(np.clip((st.loaded_q_std_ema_kg - 4.5) / 6.0, 0.0, 1.0))
        overload_term = -0.18 * st.overload_putdown_rate_ema
        eff_term = 0.06 * float(np.clip((5.2 - st.wh_per_kg_ema) / 1.5, -1.0, 1.0))

        raw = safe_term + clr_term + swing_term + overload_term + eff_term
        return float(np.clip(weight * raw, -0.35, 0.35))


class OnlineMemoryBank:
    """Unified Pure-Onboard Online Memory (`M_geo + M_ep`) with Drift-Triggered Forgetting."""

    def __init__(
        self,
        *,
        cell_size_m: float = DEFAULT_CELL_SIZE_M,
        drift_residual_thresh_m: float = 6.0,
        drift_min_ticks: int = 3,
    ) -> None:
        self.geo = OnlineGeoSurfaceMap(
            cell_size_m=cell_size_m,
            drift_residual_thresh_m=drift_residual_thresh_m,
            drift_min_ticks=drift_min_ticks,
        )
        self.ep = OnlineEpisodicLedger()
        self.current_sortie_idx: int = 1

    def begin_sortie(self, sortie_idx: int) -> None:
        self.current_sortie_idx = int(sortie_idx)
        self.geo.begin_sortie(int(sortie_idx))

    def reset(self) -> None:
        self.geo.reset()
        self.ep.reset()
        self.current_sortie_idx = 1

    def ingest_radar_tick(
        self,
        *,
        t_s: float,
        uav_pos: Any,
        radar_obs_m: float,
        radar_locked: bool,
        phase: str = "",
        q_std_2s_kg: float = 0.0,
        sortie_idx: Optional[int] = None,
    ) -> Dict[str, Any]:
        res = self.geo.ingest_radar_tick(
            t_s=t_s,
            uav_pos=uav_pos,
            radar_obs_m=radar_obs_m,
            radar_locked=radar_locked,
            phase=phase,
            q_std_2s_kg=q_std_2s_kg,
            sortie_idx=self.current_sortie_idx if sortie_idx is None else sortie_idx,
        )
        if res.get("drift_triggered"):
            self.ep.on_drift_forgetting()
        return res

    def query_surface_z(self, x: float, y: float, fallback_dem_z: float) -> float:
        return self.geo.query_surface_z(x, y, fallback_dem_z=fallback_dem_z)

    def has_geo_cell(self, x: float, y: float) -> bool:
        return self.geo.has_cell(x, y)

    def record_lap_outcome(
        self,
        candidate: Dict[str, Any],
        *,
        min_radar_clr_m: float,
        loaded_q_std_kg: float,
        overload_putdown: bool,
        lap_energy_wh: float,
        payload_kg: float,
        safe_lap: bool,
        sortie_idx: Optional[int] = None,
    ) -> None:
        self.ep.record_lap_outcome(
            candidate,
            min_radar_clr_m=min_radar_clr_m,
            loaded_q_std_kg=loaded_q_std_kg,
            overload_putdown=overload_putdown,
            lap_energy_wh=lap_energy_wh,
            payload_kg=payload_kg,
            safe_lap=safe_lap,
            sortie_idx=self.current_sortie_idx if sortie_idx is None else sortie_idx,
        )

    def score_candidate_prior(self, candidate: Dict[str, Any]) -> float:
        return self.ep.score_candidate_prior(candidate)

    def summary(self) -> Dict[str, Any]:
        active_cells = sum(1 for c in self.geo.cells.values() if c.confidence >= 0.05)
        return {
            "sortie_idx": int(self.current_sortie_idx),
            "m_geo_total_cells": len(self.geo.cells),
            "m_geo_active_cells": int(active_cells),
            "m_geo_radar_updates": int(self.geo.total_radar_updates),
            "m_geo_unlocked_skipped": int(self.geo.total_unlocked_skipped),
            "drift_events_count": len(self.geo.drift_events),
            "drift_events": list(self.geo.drift_events[-5:]),
            "m_ep_corridors": len(self.ep.corridors),
            "m_ep_laps_recorded": int(self.ep.total_laps_recorded),
            "m_ep_trust_scale": round(float(self.ep.trust_scale), 4),
            "m_ep_drift_attenuations": int(self.ep.drift_attenuations),
        }
