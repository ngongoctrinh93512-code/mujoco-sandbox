"""Pilot-Aligned Longitudinal 3D Coarse-30m-DEM Action Space for Swap-WAM v2.6.

Grounded in empirical forestry sling flight data (5,253 T100S + 7,108 scenes_20 sorties:
  - 90.6% lateral deviation < 2.5 m, median 0.72 m;
  - 81.3% cruise altitude is manual stepped left-stick altitude adjustment;
  - vertical liftoff pull median +16.6 m / 7.2 s above Pad B).

Design principles:
  1) Public 30 m x 30 m Coarse Bare-Earth DEM ONLY (`sample_coarse_30m_bare_dem`):
     - Snaps `(x, y)` to a 30 m grid (`floor(x/30)*30`, `floor(y/30)*30`).
     - Queries ONLY bare-earth `env._ground_z(gx, gy)` at the 4 surrounding 30 m grid posts
       with bilinear interpolation.
     - STRICTLY NEVER queries `env._effective_canopy_h` (0% 1 m canopy CHM!), `get_canopy_height`,
       or `get_radar_surface_offset`.
  2) `build_coarse_onboard_action_menu` (strictly requires `god_view_lookahead=False`):
     - Uses nominal unshifted coordinates `(x_nom, y_nom)` so `dynamic_drift` (+25m XY / +20m Z)
       remains an unannounced genuine drift challenge.
     - Primary axis (longitudinal 3D candidates):
         * Liftoff vertical pull height tiers above Pad B (+12.0 m low-fast, +16.6 m real-pilot
           median, +22.0 m tall-canopy liftoff);
         * Along-track longitudinal 3D stepped / slope-hugging height profiles (early-climb over
           ridge canopy, mid-track stepped boost, steady high 26.5-30.0 m, energy-saving
           slope-hug 18.5-21.5 m);
         * Legal decoupled loaded/empty speeds (9.0 / 10.0 / 10.5 / 11.5 m/s loaded, 13.7 m/s empty);
         * Dynamic payload ladder (82 / 86 / 78 / 72 / 90 kg) + Pad A `swap_battery_now`.
     - Secondary axis (tightened micro-lateral avoidance):
         * Realistic single-tree / forest-gap micro-offsets (+/-6 m, +/-10 m, +/-12 m ONLY).
     - Candidate 0 (`coarse_blind_nom_82`) is preserved bit-exact as the Coarse-30m-DEM Blind
       Onboard Rule: 82 kg, h = 21.5 m above 30 m bare DEM, v_loaded = 10.5 m/s, v_empty = 13.7 m/s.
     - Optional `memory_bank` (`OnlineMemoryBank`: `M_geo + M_ep`):
         * When provided, `M_geo` observed 5 Hz radar surface elevation overrides the 30 m coarse
           DEM ONLY on previously overflown corridor grid cells; unflown lateral cells remain
           strictly 30 m coarse bare-earth DEM!
         * `M_ep` provides bounded episodic risk/efficiency prior `mem_ep_delta_score`.
  3) Separate `build_oracle_action_menu` (Tier 2 God-View Oracle):
     - Strictly gated by `god_view_lookahead=True`; uses 1 m canopy CHM + bare-earth DP corridor.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

COARSE_DEM_GRID_M = 30.0
MAX_LEGAL_LOADED_SPEED = 13.5
MAX_LEGAL_EMPTY_SPEED = 13.7
MIN_3D_LOADED_H = 18.5
MAX_CANDIDATES = 16

# Empirical real-pilot liftoff pull tiers above Pad B (m)
LIFTOFF_PULL_LOW_FAST_M = 12.0
LIFTOFF_PULL_MEDIAN_M = 16.6
LIFTOFF_PULL_TALL_CANOPY_M = 22.0


def sample_coarse_30m_bare_dem(env: Any, x: float, y: float) -> float:
    """Query public 30 m x 30 m bare-earth DEM via bilinear interpolation over 4 surrounding 30 m posts.

    STRICT INVARIANT: Queries ONLY bare-earth `env._ground_z(gx, gy)` at 30 m grid posts.
    NEVER queries `env._effective_canopy_h` (0% 1 m canopy CHM!).
    """
    xf = float(x)
    yf = float(y)
    g = COARSE_DEM_GRID_M
    gx0 = math.floor(xf / g) * g
    gy0 = math.floor(yf / g) * g
    gx1 = gx0 + g
    gy1 = gy0 + g
    tx = (xf - gx0) / g
    ty = (yf - gy0) / g

    z00 = float(env._ground_z(gx0, gy0))
    z10 = float(env._ground_z(gx1, gy0))
    z01 = float(env._ground_z(gx0, gy1))
    z11 = float(env._ground_z(gx1, gy1))

    return (
        (1.0 - tx) * (1.0 - ty) * z00
        + tx * (1.0 - ty) * z10
        + (1.0 - tx) * ty * z01
        + tx * ty * z11
    )


def _assert_onboard_not_god_view(env: Any, fn_name: str) -> None:
    if getattr(env, "god_view_lookahead", False):
        raise RuntimeError(f"SECURITY VIOLATION: {fn_name} called on god_view_lookahead=True env!")
    if hasattr(env, "_v26_meta") and env._v26_meta.get("god_view_lookahead", False):
        raise RuntimeError(f"SECURITY VIOLATION: {fn_name} called on oracle _v26_meta env!")


def _compute_coarse_dem_seg_max(
    env: Any,
    xs_nom: np.ndarray,
    ys_nom: np.ndarray,
    n_seg_samples: int = 7,
    memory_bank: Optional[Any] = None,
) -> Tuple[np.ndarray, float]:
    """Compute segment-max surface elevation along strictly nominal `(xs_nom, ys_nom)`.

    - Baseline (`memory_bank=None`): strictly 30 m bare-earth DEM ONLY (0% 1 m CHM).
    - Online Memory (`memory_bank!=None`): queries `memory_bank.query_surface_z(sx, sy, fallback_dem_z=z_dem)`
      which overrides 30 m bare DEM ONLY on previously overflown 5 m x 5 m radar cells while
      leaving unflown cells strictly bit-exact equal to 30 m bare-earth DEM.
    """
    n_k = len(xs_nom)
    dem_seg_max = np.zeros(n_k, dtype=float)
    n_tot = 0
    n_mem_hits = 0
    for k in range(n_k):
        u_lo = max(0.0, float(k) - 0.55)
        u_hi = min(float(n_k - 1), float(k) + 0.55)
        us = np.linspace(u_lo, u_hi, n_seg_samples)
        best_z = -1e9
        for u in us:
            i0 = int(math.floor(u))
            i1 = min(n_k - 1, i0 + 1)
            frac = u - i0
            sx = (1.0 - frac) * float(xs_nom[i0]) + frac * float(xs_nom[i1])
            sy = (1.0 - frac) * float(ys_nom[i0]) + frac * float(ys_nom[i1])
            z_dem = sample_coarse_30m_bare_dem(env, sx, sy)
            n_tot += 1
            if memory_bank is not None:
                if memory_bank.has_geo_cell(sx, sy):
                    n_mem_hits += 1
                z_surf = float(memory_bank.query_surface_z(sx, sy, fallback_dem_z=z_dem))
            else:
                z_surf = z_dem
            if z_surf > best_z:
                best_z = z_surf
        dem_seg_max[k] = best_z
    hit_frac = float(n_mem_hits) / float(max(n_tot, 1))
    return dem_seg_max, hit_frac


def _smooth_zs_world(dem_seg_max: np.ndarray, hs: np.ndarray) -> np.ndarray:
    """Add vertical clearance profile `hs` and apply 2-pass monotone-envelope smoothing."""
    raw_zw = np.asarray(dem_seg_max, dtype=float) + np.asarray(hs, dtype=float)
    zw = raw_zw.copy()
    for _ in range(2):
        sm = zw.copy()
        sm[1:-1] = np.maximum(raw_zw[1:-1], 0.25 * zw[:-2] + 0.50 * zw[1:-1] + 0.25 * zw[2:])
        zw = sm
    return zw


def build_coarse_outbound_waypoints(
    env: Any,
    *,
    dist_m: float,
    h_margin_m: float = 21.5,
    nominal_arc: float = 0.0,
    memory_bank: Optional[Any] = None,
) -> List[List[float]]:
    """Build outbound (Pad A -> nominal Pad B) 30 m bare-earth DEM (+ optional M_geo) waypoints (0% CHM)."""
    _assert_onboard_not_god_view(env, "build_coarse_outbound_waypoints")
    nom_d = float(getattr(env, "_nominal_d_m", dist_m))
    base = np.linspace(0.0, 1.0, 13)
    xs_nom = nom_d * (1.0 - base)  # index 0 = nominal Pad B (x=nom_d), index 12 = Pad A (x=0)
    ys_nom = float(nominal_arc) * (np.sin(np.pi * base) ** 2)
    hs = np.full(13, float(max(MIN_3D_LOADED_H, h_margin_m)), dtype=float)
    dem_seg_max, _ = _compute_coarse_dem_seg_max(env, xs_nom, ys_nom, memory_bank=memory_bank)
    zw = _smooth_zs_world(dem_seg_max, hs)
    # Ordered Pad A -> nominal Pad B (k = 1..11) for env._custom_waypoints_xyz
    return [
        [round(float(nom_d * k / 12.0), 3), round(float(ys_nom[12 - k]), 3), round(float(zw[12 - k]), 2)]
        for k in range(1, 12)
    ]


def _estimate_energy_need_v26(
    *,
    kg: float,
    length_m: float,
    dist_m: float,
    h_mean_m: float,
    base_est_wh: float,
    pad_wh: float,
    budget_wh: float,
) -> Dict[str, Any]:
    """Onboard v2.6 conservative energy feasibility estimator (uses zero privileged canopy)."""
    sag_mult = 1.0 + 0.44 * (max(0.0, (float(kg) - 80.0) / 14.0) ** 1.25)
    est_v25 = float(base_est_wh) * sag_mult
    detour = max(0.0, float(length_m) / max(float(dist_m), 1.0) - 1.0)
    extra = (detour * 0.39 + max(0.0, float(h_mean_m) - 24.5) * 0.002) * est_v25
    est_tot = est_v25 + extra
    eff_budget = max(0.0, float(budget_wh) - 85.0)
    need = est_tot + float(pad_wh)
    return {
        "estimate": round(est_tot, 2),
        "pad": round(float(pad_wh), 2),
        "need": round(need, 2),
        "budget": round(eff_budget, 2),
        "allow": bool(need <= eff_budget),
    }


def _make_candidate(
    *,
    name: str,
    kg: float,
    ys: np.ndarray,
    hs: np.ndarray,
    v_loaded: float,
    v_empty: float,
    dist_m: float,
    base_est_wh: float,
    pad_wh: float,
    budget_wh: float,
    vs_arr: Optional[np.ndarray] = None,
    zs_world: Optional[np.ndarray] = None,
    action_type: str = "fly",
    liftoff_pull_m: float = LIFTOFF_PULL_MEDIAN_M,
    liftoff_h_margin_m: Optional[float] = None,
    profile_tag: str = "nom21",
    mem_geo_hit_frac: float = 0.0,
    memory_bank: Optional[Any] = None,
) -> Dict[str, Any]:
    v_ld = float(min(max(v_loaded, 5.0), MAX_LEGAL_LOADED_SPEED))
    v_em = float(min(max(v_empty, 6.0), MAX_LEGAL_EMPTY_SPEED))
    assert v_ld <= MAX_LEGAL_LOADED_SPEED + 1e-6, f"Illegal loaded speed {v_ld}"
    assert v_em <= MAX_LEGAL_EMPTY_SPEED + 1e-6, f"Illegal empty speed {v_em}"

    ys_a = np.asarray(ys, dtype=float).round(3)
    hs_a = np.clip(np.asarray(hs, dtype=float), MIN_3D_LOADED_H, 48.0).round(2)
    vs_a = (
        np.full(13, v_ld, dtype=float)
        if vs_arr is None
        else np.clip(np.asarray(vs_arr, dtype=float), 5.0, MAX_LEGAL_LOADED_SPEED).round(2)
    )

    if zs_world is not None:
        zw = np.asarray(zs_world, dtype=float).round(2)
        length = float(np.sqrt((dist_m / 12.0) ** 2 + np.diff(ys_a) ** 2 + np.diff(zw) ** 2).sum())
        zs_list = zw.tolist()
    else:
        length = float(np.hypot(np.diff(ys_a), dist_m / 12.0).sum())
        zs_list = None

    off = float(ys_a[int(np.argmax(np.abs(ys_a)))])
    h_mean = float(np.mean(hs_a))
    h_min = float(np.min(hs_a))
    lift_hm = float(liftoff_h_margin_m) if liftoff_h_margin_m is not None else max(MIN_3D_LOADED_H, float(hs_a[0]))

    if action_type == "swap_battery":
        req = {"estimate": 0.0, "pad": 0.0, "need": 0.0, "budget": max(0.0, budget_wh - 144.0), "allow": True}
        corridor_key = "swap_battery"
    else:
        req = _estimate_energy_need_v26(
            kg=kg,
            length_m=length,
            dist_m=dist_m,
            h_mean_m=h_mean,
            base_est_wh=base_est_wh,
            pad_wh=pad_wh,
            budget_wh=budget_wh,
        )
        lat_bin = int(round(off / 2.0) * 2)
        corridor_key = f"lat{lat_bin:+d}_{profile_tag}"

    cand: Dict[str, Any] = {
        "name": name,
        "action_type": action_type,
        "kg": float(kg),
        "ys": ys_a.tolist(),
        "offset": round(off, 3),
        "speed": v_ld,
        "v_empty": v_em,
        "height": round(h_mean, 2),
        "h_min": round(h_min, 2),
        "liftoff_pull_m": round(float(liftoff_pull_m), 2),
        "liftoff_h_margin_m": round(lift_hm, 2),
        "profile_tag": str(profile_tag),
        "corridor_key": corridor_key,
        "vs": vs_a.tolist(),
        "hs": hs_a.tolist(),
        "zs_world": zs_list,
        "length": round(length, 2),
        "mem_geo_hit_frac": round(float(mem_geo_hit_frac), 4),
        "mem_ep_delta_score": 0.0,
        **req,
    }
    if memory_bank is not None:
        cand["mem_ep_delta_score"] = round(float(memory_bank.score_candidate_prior(cand)), 5)
    return cand


def build_coarse_onboard_action_menu(
    env: Any,
    *,
    dist_m: float,
    soc_pct: float,
    base_est_wh: float,
    pad_wh: float,
    budget_wh: float,
    lap_idx: int,
    completed_laps: Optional[List[Dict[str, Any]]] = None,
    nominal_arc: float = 0.0,
    allow_swap_option: bool = True,
    memory_bank: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Build Pilot-Aligned Coarse-30m-DEM Onboard 3D action menu (<=16 candidates, 0% 1 m CHM).

    STRICT INVARIANTS:
      - Requires `god_view_lookahead=False`.
      - Queries ONLY 30 m bare-earth DEM via `sample_coarse_30m_bare_dem` at nominal unshifted `(x_nom, y_nom)`.
      - NEVER calls `env._effective_canopy_h` (0% 1 m canopy CHM!).
      - Candidate 0 (`coarse_blind_nom_82`) is preserved bit-exact as the Coarse-30m-DEM Blind
        Onboard Rule (82 kg, h=21.5 m above 30 m bare DEM, v_loaded=10.5 m/s, v_empty=13.7 m/s).
      - When `memory_bank` is supplied, `M_geo` overrides 30 m bare DEM ONLY on previously
        overflown corridor grid cells; unflown lateral cells remain strictly 30 m coarse DEM!
    """
    _assert_onboard_not_god_view(env, "build_coarse_onboard_action_menu")

    # Under dynamic_drift, strictly use nominal unshifted mission distance (unaware of unannounced Pad B shift)
    nom_d = float(getattr(env, "_nominal_d_m", dist_m))
    base = np.linspace(0.0, 1.0, 13)  # base[0]=0.0 at nominal Pad B (liftoff), base[12]=1.0 at Pad A
    xs_nom = nom_d * (1.0 - base)
    arch = np.sin(np.pi * base) ** 2
    nom_ys = float(nominal_arc) * arch

    prev_q_std = 0.0
    if completed_laps:
        prev_q_std = float(completed_laps[-1].get("loaded_q_std_kg", 0.0))

    # Longitudinal 3D height profiles grounded in real pilot left-stick altitude control:
    #   - h_nom: 21.5 m real-pilot median slope-hugging corridor
    #   - h_slope_hug_low: 18.5-21.5 m energy-saving slope-hug with low-fast +12.0 m liftoff
    #   - h_early_climb: tall-canopy +22.0 m liftoff -> early ridge climb (27.0 -> 28.5 -> 22.0 m)
    #   - h_mid_step_boost: +16.6 m median liftoff -> manual stepped mid-track boost (21.5 -> 28.0 -> 21.5 m)
    #   - h_steady_high: steady high 26.5 m plateau (+22.0 m liftoff)
    #   - h_steady_top: steady high 30.0 m tall-canopy clearance (+22.0 m liftoff)
    h_nom = np.full(13, 21.5, dtype=float)
    h_slope_hug_low = np.round(18.5 + 3.0 * np.sin(np.pi * base), 2)
    h_early_climb = np.array(
        [27.0, 28.0, 28.5, 28.5, 28.5, 28.5, 28.0, 26.5, 25.0, 24.0, 23.0, 22.0, 22.0],
        dtype=float,
    )
    h_mid_step_boost = np.array(
        [21.5, 21.5, 23.0, 26.5, 28.0, 28.0, 28.0, 28.0, 26.5, 23.5, 21.5, 21.5, 21.5],
        dtype=float,
    )
    h_steady_high = np.full(13, 26.5, dtype=float)
    h_steady_top = np.full(13, 30.0, dtype=float)

    # Legal decoupled speed profile: 10.0 m/s at departure/approach, 11.5 m/s mid-track, 13.7 m/s empty
    vs_asym = np.where((base > 0.15) & (base < 0.85), 11.5, 10.0)

    # Tuple layout: (name, kg, ys, hs, v_loaded, v_empty, vs_arr, liftoff_pull_m, liftoff_h_margin_m, profile_tag)
    specs = [
        # === PRIMARY AXIS: Longitudinal 3D Pilot-Aligned Candidates ===
        # 0: Coarse-30m-DEM Blind Onboard Rule (bit-exact anchor: 82 kg, h=21.5 m, +16.6 m liftoff, 10.5 / 13.7 m/s)
        ("coarse_blind_nom_82", 82.0, nom_ys, h_nom, 10.5, 13.7, None, LIFTOFF_PULL_MEDIAN_M, 21.5, "nom21"),
        # Dynamic payload ladder along nominal 3D corridor (86 / 78 / 72 kg)
        ("pilot_nom_86", 86.0, nom_ys, h_nom, 10.5, 13.7, None, LIFTOFF_PULL_MEDIAN_M, 21.5, "nom21"),
        ("pilot_nom_78", 78.0, nom_ys, h_nom, 10.5, 13.7, None, LIFTOFF_PULL_MEDIAN_M, 21.5, "nom21"),
        ("pilot_nom_72", 72.0, nom_ys, h_nom, 10.5, 13.7, None, LIFTOFF_PULL_MEDIAN_M, 21.5, "nom21"),
        # Liftoff +12.0 m low-fast + energy-saving slope-hug (18.5-21.5 m) + 11.5 m/s fast loaded
        ("pilot_lift12_hug_fast115_82", 82.0, nom_ys, h_slope_hug_low, 11.5, 13.7, None, LIFTOFF_PULL_LOW_FAST_M, 18.5, "hug19"),
        # Liftoff +22.0 m tall-canopy + early-climb over ridge canopy (27.0 -> 28.5 -> 22.0 m)
        ("pilot_lift22_earlyclimb_82", 82.0, nom_ys, h_early_climb, 10.0, 13.7, None, LIFTOFF_PULL_TALL_CANOPY_M, 26.5, "early28"),
        # Liftoff +16.6 m median + manual stepped mid-track boost (21.5 -> 28.0 -> 21.5 m)
        ("pilot_midstep28_82", 82.0, nom_ys, h_mid_step_boost, 10.0, 13.7, None, LIFTOFF_PULL_MEDIAN_M, 21.5, "step28"),
        # Steady high 26.5 m + anti-swing asymmetric speed (10.0 / 11.5 m/s loaded, 13.7 m/s empty)
        ("pilot_high26_asym_82", 82.0, nom_ys, h_steady_high, 10.0, 13.7, vs_asym, LIFTOFF_PULL_TALL_CANOPY_M, 26.5, "high26"),
        # Steady high 30.0 m + gust-safe 9.0 m/s loaded + 78 kg conservative payload
        ("pilot_high30_gust90_78", 78.0, nom_ys, h_steady_top, 9.0, 13.7, None, LIFTOFF_PULL_TALL_CANOPY_M, 28.5, "top30"),
        # === SECONDARY AXIS: Tightened Micro-Lateral Single-Tree / Forest-Gap Offsets (+/-6 m, +/-10 m, +/-12 m) ===
        ("pilot_lat_left6_step_82", 82.0, nom_ys - 6.0 * arch, h_mid_step_boost, 10.0, 13.7, None, LIFTOFF_PULL_MEDIAN_M, 21.5, "step28"),
        ("pilot_lat_right6_step_82", 82.0, nom_ys + 6.0 * arch, h_mid_step_boost, 10.0, 13.7, None, LIFTOFF_PULL_MEDIAN_M, 21.5, "step28"),
        ("pilot_lat_left10_h26_82", 82.0, nom_ys - 10.0 * arch, h_steady_high, 10.0, 13.7, None, LIFTOFF_PULL_TALL_CANOPY_M, 26.5, "high26"),
        ("pilot_lat_right10_h26_82", 82.0, nom_ys + 10.0 * arch, h_steady_high, 10.0, 13.7, None, LIFTOFF_PULL_TALL_CANOPY_M, 26.5, "high26"),
        ("pilot_lat_left12_early_78", 78.0, nom_ys - 12.0 * arch, h_early_climb, 10.0, 13.7, None, LIFTOFF_PULL_TALL_CANOPY_M, 26.5, "early28"),
        ("pilot_lat_right12_early_78", 78.0, nom_ys + 12.0 * arch, h_early_climb, 10.0, 13.7, None, LIFTOFF_PULL_TALL_CANOPY_M, 26.5, "early28"),
        # Heavy 90 kg payload option (available when energy budget allows & swap slot not reserved)
        ("pilot_nom_90_slow", 90.0, nom_ys, h_nom, 9.0, 13.7, None, LIFTOFF_PULL_MEDIAN_M, 21.5, "nom21"),
    ]
    if prev_q_std > 6.5:
        specs.append(
            ("pilot_gust90_early_72", 72.0, nom_ys, h_early_climb, 9.0, 13.7, None, LIFTOFF_PULL_TALL_CANOPY_M, 26.5, "early28")
        )

    dem_cache: Dict[tuple, Tuple[np.ndarray, float]] = {}

    def get_zs_world(ys_arr: np.ndarray, hs_arr: np.ndarray) -> Tuple[np.ndarray, float]:
        y_key = tuple(np.asarray(ys_arr, dtype=float).round(3).tolist())
        if y_key not in dem_cache:
            dem_cache[y_key] = _compute_coarse_dem_seg_max(env, xs_nom, ys_arr, memory_bank=memory_bank)
        seg_max, hit_frac = dem_cache[y_key]
        return _smooth_zs_world(seg_max, hs_arr), hit_frac

    include_swap = bool(allow_swap_option and lap_idx >= 1 and soc_pct <= 45.0)
    max_fly = MAX_CANDIDATES - (1 if include_swap else 0)

    options: List[Dict[str, Any]] = []
    seen = set()
    for name, kg, ys, hs, v_ld, v_em, vs_a, lift_pull, lift_hm, prof_tag in specs:
        zw, hit_frac = get_zs_world(ys, hs)
        cand = _make_candidate(
            name=name,
            kg=kg,
            ys=ys,
            hs=hs,
            v_loaded=v_ld,
            v_empty=v_em,
            dist_m=nom_d,
            base_est_wh=base_est_wh,
            pad_wh=pad_wh,
            budget_wh=budget_wh,
            vs_arr=vs_a,
            zs_world=zw,
            liftoff_pull_m=lift_pull,
            liftoff_h_margin_m=lift_hm,
            profile_tag=prof_tag,
            mem_geo_hit_frac=hit_frac,
            memory_bank=memory_bank,
        )
        sig = (cand["kg"], tuple(cand["ys"]), cand["speed"], tuple(cand["hs"]), cand["v_empty"])
        if cand["allow"] and sig not in seen:
            seen.add(sig)
            options.append(cand)
        if len(options) >= max_fly:
            break

    if include_swap:
        swap_cand = _make_candidate(
            name="swap_battery_now",
            kg=0.0,
            ys=np.zeros(13, dtype=float),
            hs=h_nom,
            v_loaded=10.0,
            v_empty=MAX_LEGAL_EMPTY_SPEED,
            dist_m=nom_d,
            base_est_wh=0.0,
            pad_wh=0.0,
            budget_wh=budget_wh,
            action_type="swap_battery",
            liftoff_pull_m=0.0,
            liftoff_h_margin_m=21.5,
            profile_tag="swap",
            memory_bank=memory_bank,
        )
        options.append(swap_cand)

    return options[:MAX_CANDIDATES]


def build_oracle_action_menu(
    env: Any,
    *,
    dist_m: float,
    soc_pct: float,
    base_est_wh: float,
    pad_wh: float,
    budget_wh: float,
    lap_idx: int,
    nominal_arc: float = 0.0,
) -> List[Dict[str, Any]]:
    """Tier 2 Full-Map God-View Oracle 3D corridor menu (1 m canopy CHM + bare DEM).

    STRICTLY gated by `god_view_lookahead=True`!
    """
    if not getattr(env, "god_view_lookahead", False):
        raise RuntimeError("SECURITY VIOLATION: build_oracle_action_menu requires god_view_lookahead=True!")
    if hasattr(env, "_v26_meta") and not env._v26_meta.get("god_view_lookahead", False):
        raise RuntimeError("SECURITY VIOLATION: build_oracle_action_menu called on non-oracle onboard env!")

    d = float(dist_m)
    base = np.linspace(0.0, 1.0, 13)
    xs = d * (1.0 - base)
    nom_ys = float(nominal_arc) * (np.sin(np.pi * base) ** 2)
    y_offsets = np.array([-24.0, -18.0, -12.0, -6.0, 0.0, 6.0, 12.0, 18.0, 24.0], dtype=float)

    n_k, n_y = 13, len(y_offsets)
    dp_cost = np.full((n_k, n_y), 1e9, dtype=float)
    dp_prev = np.zeros((n_k, n_y), dtype=int)
    grid_y = np.zeros((n_k, n_y), dtype=float)
    grid_gz = np.zeros((n_k, n_y), dtype=float)
    grid_chm = np.zeros((n_k, n_y), dtype=float)

    for k in range(n_k):
        x = float(xs[k])
        for j_y, dy in enumerate(y_offsets):
            y = 0.0 if (k == 0 or k == n_k - 1) else float(nom_ys[k] + dy)
            grid_y[k, j_y] = y
            grid_gz[k, j_y] = float(env._ground_z(x, y))
            grid_chm[k, j_y] = float(env._effective_canopy_h(x, y))

    mid = int(np.argmin(np.abs(y_offsets)))
    dp_cost[0, mid] = 0.0
    for k in range(1, n_k):
        for j_y in range(n_y):
            if k == n_k - 1 and j_y != mid:
                continue
            node_c = 1.6 * grid_chm[k, j_y] + 0.25 * grid_gz[k, j_y] + 0.04 * abs(y_offsets[j_y])
            for p_y in range(n_y):
                if dp_cost[k - 1, p_y] >= 1e8:
                    continue
                step_dy = abs(grid_y[k, j_y] - grid_y[k - 1, p_y])
                if step_dy > 6.5:
                    continue
                c = dp_cost[k - 1, p_y] + node_c + 0.35 * step_dy
                if c < dp_cost[k, j_y]:
                    dp_cost[k, j_y] = c
                    dp_prev[k, j_y] = p_y

    gap_idx = np.zeros(n_k, dtype=int)
    gap_idx[-1] = mid
    for k in range(n_k - 2, -1, -1):
        gap_idx[k] = dp_prev[k + 1, gap_idx[k + 1]]

    raw_ys = np.array([grid_y[k, gap_idx[k]] for k in range(n_k)], dtype=float)
    gap_ys = raw_ys.copy()
    for _ in range(2):
        sm_y = gap_ys.copy()
        sm_y[1:-1] = 0.25 * gap_ys[:-2] + 0.50 * gap_ys[1:-1] + 0.25 * gap_ys[2:]
        sm_y[0] = 0.0
        sm_y[-1] = 0.0
        gap_ys = sm_y
    gap_gz = np.array([float(env._ground_z(float(xs[k]), float(gap_ys[k]))) for k in range(n_k)], dtype=float)
    gap_chm = np.array([float(env._effective_canopy_h(float(xs[k]), float(gap_ys[k]))) for k in range(n_k)], dtype=float)
    gap_hs = np.clip(23.0 + 0.20 * gap_chm, 23.0, 29.0)
    raw_zw = gap_gz + gap_chm + gap_hs
    gap_zw = raw_zw.copy()
    for _ in range(2):
        sm_z = gap_zw.copy()
        sm_z[1:-1] = np.maximum(raw_zw[1:-1], 0.25 * gap_zw[:-2] + 0.50 * gap_zw[1:-1] + 0.25 * gap_zw[2:])
        gap_zw = sm_z

    options: List[Dict[str, Any]] = []
    for kg in (82.0, 86.0, 78.0, 72.0):
        cand = _make_candidate(
            name=f"oracle_canopy_gap_{int(kg)}",
            kg=kg,
            ys=gap_ys,
            hs=gap_hs,
            v_loaded=11.0,
            v_empty=MAX_LEGAL_EMPTY_SPEED,
            dist_m=d,
            base_est_wh=base_est_wh,
            pad_wh=pad_wh,
            budget_wh=budget_wh,
            zs_world=gap_zw,
            liftoff_pull_m=LIFTOFF_PULL_TALL_CANOPY_M,
            liftoff_h_margin_m=float(np.min(gap_hs)),
            profile_tag="oracle_gap",
        )
        if cand["allow"]:
            options.append(cand)
    return options


def action_to_tokens_16x7(action: Dict[str, Any]) -> np.ndarray:
    """Convert any v2.6 candidate action into OpenWAM's canonical [16, 7] action token sequence."""
    t = (np.arange(16, dtype=np.float32) + 0.5) / 16.0
    grid = np.linspace(0.0, 1.0, 13, dtype=np.float32)
    y = np.interp(t, grid, np.asarray(action["ys"], dtype=np.float32))
    v = np.interp(t, grid, np.asarray(action["vs"], dtype=np.float32))
    h = np.interp(t, grid, np.asarray(action["hs"], dtype=np.float32))
    is_swap = 1.0 if action.get("action_type") == "swap_battery" else 0.0
    kg_norm = 0.0 if is_swap > 0.5 else float(action["kg"]) / 72.0
    arr = np.stack(
        [
            np.full(16, kg_norm, dtype=np.float32),
            y / 30.0,
            v / 12.0,
            np.full(16, 1.0 - is_swap, dtype=np.float32),
            h / 30.0,
            np.ones(16, dtype=np.float32),
            t + 1.0 / 32.0,
        ],
        axis=1,
    )
    assert arr.shape == (16, 7) and np.isfinite(arr).all()
    return arr
