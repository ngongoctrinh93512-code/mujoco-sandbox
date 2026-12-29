"""Structural Revealed-Preference Inversion of Fujian Pad Land Rent & Tricycle Cost.

Uses:
  1. 139,361 real Fujian Zhushan sorties (/data/bamboo_mujoco_sim/inputs/zhushan_v2/02_竹山架次.parquet)
  2. Exact 500 Hz MuJoCo 20-site OLS energy/time surface (pad_counterfactual.json)
  3. Engineering tricycle & UAV benchmarks (table4_eng_params.csv)

Identifies:
  - Marginal UAV cost gradient dC_uav / d(100m) [RMB / ton / 100m]
  - Implied Fujian tricycle / unpaved-track hauling cost c_tri [RMB / ton / 100m & RMB / ton / km]
  - Implied Fujian temporary pad land rent / clearing / tea-cropland avoidance premium R_pad [RMB / ton & RMB / site-day]
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
import numpy as np
import pandas as pd

PARQUET = Path("/data/bamboo_mujoco_sim/inputs/zhushan_v2/02_竹山架次.parquet")
PAD_CF = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/beamer_rl_discovery/pad_counterfactual.json")
OUT_JSON = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/latest_multipilot_20261218/fujian_rent_tricycle_inversion.json")

W_TIME_YUAN_H = 40.005397789686
C_ELEC_YUAN_KWH = 0.7936234346310782
C_SWAP_YUAN = 18.66
TAU_SWAP_S = 90.0
USABLE_WH_T100S = 1600.0  # ~83% SoC usable (98% -> 15%)


def compute_500hz_marginal_uav_cost() -> Dict[str, float]:
    pc = json.loads(PAD_CF.read_text(encoding="utf-8"))
    # Average across T100S q=75 & q=93.4 at v=11.2 (human cruise) and v=12.6 (RL cruise)
    res = {}
    for key, q in [("q75.0_v11.2", 75.0), ("q93.4_v11.2", 93.4), ("q93.4_v12.6", 93.4)]:
        m = pc["ols_surface_500hz_20sites"].get(key)
        if not m:
            continue
        de_per_100m = float(m["beta_e"][1]) * 100.0  # Wh per lap per 100m
        dt_per_100m = float(m["beta_t"][1]) * 100.0  # s per lap per 100m
        # Per-lap marginal cost: flight time + electricity + amortized battery swap/depreciation share
        c_swap_full = C_SWAP_YUAN + W_TIME_YUAN_H * (TAU_SWAP_S / 3600.0)
        dc_lap_time = W_TIME_YUAN_H * (dt_per_100m / 3600.0)
        dc_lap_elec = C_ELEC_YUAN_KWH * (de_per_100m / 1000.0)
        dc_lap_bat = c_swap_full * (de_per_100m / USABLE_WH_T100S)
        dc_lap_tot = dc_lap_time + dc_lap_elec + dc_lap_bat
        dc_per_ton_100m = dc_lap_tot / (q / 1000.0)
        res[key] = {
            "de_wh_per_100m": round(de_per_100m, 2),
            "dt_s_per_100m": round(dt_per_100m, 2),
            "dc_yuan_per_ton_100m": round(dc_per_ton_100m, 2),
            "dc_yuan_per_ton_km": round(dc_per_ton_100m * 10.0, 1),
        }
    return res


def main():
    mc_uav = compute_500hz_marginal_uav_cost()
    # Reference human-cruise marginal UAV cost (T100S ~75 kg, v=11.2 m/s):
    mc_ref_100m = mc_uav.get("q75.0_v11.2", list(mc_uav.values())[0])["dc_yuan_per_ton_100m"]
    mc_rl_100m = mc_uav.get("q93.4_v12.6", list(mc_uav.values())[-1])["dc_yuan_per_ton_100m"]

    df = pd.read_parquet(PARQUET)
    print("Provinces in parquet:", df["province_name"].value_counts(dropna=False).head(8).to_dict(), flush=True)
    # Use ALL Fujian + Zhushan bamboo lifting sorties with valid road geometry (note: some rows have null province_name but belong to Zhushan Nanping!)
    fj = df[
        (df["province_name"].isna() | df["province_name"].astype(str).str.contains("福建", na=False))
        & (df["range_m"].notna())
        & (df["range_m"] >= 30.0)
        & (df["range_m"] <= 1500.0)
        & (df["road_base_hard_m"].notna())
        & (df["road_far_hard_m"].notna())
    ].copy()
    print(f"Fujian bamboo lifting sorties with valid road geometry: {len(fj):,} across {fj['site_id'].nunique():,} sites & {fj['site_day_id'].nunique():,} site-days", flush=True)

    # Collapse to site-day level (each site-day is one Pad A selection decision!)
    fj["ton_sortie"] = fj["net_payload_kg"].fillna(fj["payload_kg"]).clip(0, 1000) / 1000.0
    sd = fj.groupby("site_day_id").agg(
        site_id=("site_id", "first"),
        county=("county_name", "first"),
        n_sorties=("record_id", "count"),
        tons_day=("ton_sortie", "sum"),
        range_m=("range_m", "median"),
        dh_m=("dh_m", "median"),
        slope_far=("slope_far", "median"),
        slope_base=("slope_base", "median"),
        road_base_hard_m=("road_base_hard_m", "median"),
        road_base_unpaved_m=("road_base_unpaved_m", "median"),
        road_base_any_m=("road_base_any_m", "median"),
        road_far_hard_m=("road_far_hard_m", "median"),
        road_far_unpaved_m=("road_far_unpaved_m", "median"),
        road_far_any_m=("road_far_any_m", "median"),
        tea_share=("tea_share", "median"),
        wc_crop=("wc_crop", "median"),
        wc_built=("wc_built", "median"),
        bamboo_base_share=("bamboo_base_share", "median"),
        bamboo_far_share=("bamboo_far_share", "median"),
        end_soc=("battery_end_pct", "median"),
    ).reset_index()

    sd_work = sd[(sd["n_sorties"] >= 3) & (sd["tons_day"] >= 0.5)].copy()
    print(f"Active Fujian site-days (>=3 sorties): {len(sd_work):,}, median tons/day={sd_work['tons_day'].median():.2f} t, mean={sd_work['tons_day'].mean():.2f} t", flush=True)

    # --- 1. PAD A PLACEMENT REGIMES IN FUJIAN ---
    on_hard = sd_work["road_base_hard_m"] <= 25.0
    on_unpaved = (sd_work["road_base_hard_m"] > 25.0) & (sd_work["road_base_unpaved_m"] <= 30.0)
    off_road = (sd_work["road_base_hard_m"] > 25.0) & (sd_work["road_base_unpaved_m"] > 30.0)

    regimes = {
        "on_hard_road_le25m": {
            "n_site_days": int(on_hard.sum()),
            "share_pct": round(100.0 * float(on_hard.mean()), 1),
            "med_range_m": round(float(sd_work.loc[on_hard, "range_m"].median()), 1),
            "med_road_far_hard_m": round(float(sd_work.loc[on_hard, "road_far_hard_m"].median()), 1),
            "med_tons_day": round(float(sd_work.loc[on_hard, "tons_day"].median()), 2),
        },
        "on_unpaved_tricycle_track": {
            "n_site_days": int(on_unpaved.sum()),
            "share_pct": round(100.0 * float(on_unpaved.mean()), 1),
            "med_road_base_hard_m": round(float(sd_work.loc[on_unpaved, "road_base_hard_m"].median()), 1),
            "med_range_m": round(float(sd_work.loc[on_unpaved, "range_m"].median()), 1),
            "med_road_far_hard_m": round(float(sd_work.loc[on_unpaved, "road_far_hard_m"].median()), 1),
            "med_tons_day": round(float(sd_work.loc[on_unpaved, "tons_day"].median()), 2),
        },
        "off_road_pad": {
            "n_site_days": int(off_road.sum()),
            "share_pct": round(100.0 * float(off_road.mean()), 1),
            "med_road_base_hard_m": round(float(sd_work.loc[off_road, "road_base_hard_m"].median()), 1),
            "med_range_m": round(float(sd_work.loc[off_road, "range_m"].median()), 1),
            "med_tons_day": round(float(sd_work.loc[off_road, "tons_day"].median()), 2),
        },
    }

    # --- 2. REVEALED-PREFERENCE INVERSION OF TRICYCLE COST c_tri ---
    # Look at deep-mountain parcels (road_far_hard_m >= 250m) that have an unpaved forestry track nearby (road_far_unpaved_m < road_far_hard_m - 50m).
    # Operators choose Pad A along the unpaved track: how much UAV distance is substituted by 100m of tricycle track?
    sub_tri = sd_work[
        (sd_work["road_far_hard_m"] >= 200.0)
        & (sd_work["road_far_hard_m"] <= 1200.0)
        & (sd_work["road_base_unpaved_m"] <= 35.0)
    ].copy()

    # Interior-solution trade-off:
    # When road_far_hard_m increases by 1m, how much goes into UAV range_m vs tricycle leg road_base_hard_m?
    X_t = np.column_stack([
        np.ones(len(sub_tri)),
        sub_tri["road_far_hard_m"].to_numpy(float),
        sub_tri["slope_base"].fillna(15.0).to_numpy(float),
        np.abs(sub_tri["dh_m"].fillna(0.0).to_numpy(float)),
    ])
    b_uav, *_ = np.linalg.lstsq(X_t, sub_tri["range_m"].to_numpy(float), rcond=None)
    b_tri, *_ = np.linalg.lstsq(X_t, sub_tri["road_base_hard_m"].to_numpy(float), rcond=None)
    share_tri_margin = float(b_tri[1])
    share_uav_margin = float(b_uav[1])

    # Discrete choice logit on P(push Pad A >25m onto unpaved track | road_far_hard_m, tons_day, slope_base):
    # Break-even distance d_far_be where 50% of crews switch from hard-road Pad A to pushing tricycle onto unpaved track:
    sub_sw = sd_work[
        (sd_work["road_far_hard_m"] >= 80.0)
        & (sd_work["road_far_hard_m"] <= 800.0)
        & (sd_work["road_far_unpaved_m"] <= 150.0)
    ].copy()
    sub_sw["pushed_tri"] = (sub_sw["road_base_hard_m"] > 30.0).astype(float)
    # Bin by road_far_hard_m to find empirical switching threshold
    bins = [(80, 180), (180, 280), (280, 400), (400, 600), (600, 800)]
    switch_curve = []
    for lo, hi in bins:
        g = sub_sw[(sub_sw["road_far_hard_m"] >= lo) & (sub_sw["road_far_hard_m"] < hi)]
        if len(g) >= 20:
            switch_curve.append({
                "road_far_hard_bin_m": f"{lo}-{hi}",
                "n": int(len(g)),
                "push_tricycle_pct": round(100.0 * float(g["pushed_tri"].mean()), 1),
                "med_uav_range_m": round(float(g["range_m"].median()), 1),
                "med_tri_leg_m": round(float(g["road_base_hard_m"].median()), 1),
            })

    # Engineering tricycle baseline from table4_eng_params.csv:
    # 500 kg/trip, 400 RMB / 8h = 50 RMB/h, loaded 20km/h (5.56 m/s) + empty 8km/h (2.22 m/s), 180s load/unload:
    # Fixed load/unload cost per ton = (50 * 180/3600) / 0.5 = 5.0 RMB/ton
    # Marginal travel time per 100m round-trip = 100/5.556 + 100/2.222 = 63.0 s -> cost = (50 * 63/3600) / 0.5 = 1.75 RMB/ton/100m (17.5 RMB/ton/km)
    eng_tri_fixed_yuan_t = 5.0
    eng_tri_mc_100m = 1.75

    # Revealed-preference implied effective tricycle + forestry-track cost at interior equilibrium:
    # For crews operating on unpaved tracks (on_unpaved), at the observed stopping point:
    #   dC_uav / dd_uav (slope-adjusted) == c_tri_eff + d(pad_friction)/dd
    # Since crews split marginal distance (share_tri_margin vs share_uav_margin) and stop pushing tricycle when remaining UAV range_m med ~ 210-260m:
    # Look at the revealed UAV distance saved per site-day when pushing onto unpaved track vs staying on hard road (controlling for road_far_hard_m):
    # At the switching indifference point (where push_tricycle_pct ~ 50%), UAV savings = mc_ref_100m * (delta_d_uav / 100) must cover tricycle fixed + marginal + temp pad setup!
    # Also compute direct convex-cost calibration: if marginal tricycle cost increases with rough mountain grade s:
    #   c_tri_eff = mc_ref_100m * (uav_share / (uav_share + tri_share))? Wait: in FOC with convex friction,
    #   strictly at any interior Pad A along an unpaved track, the marginal cost of moving Pad A 100m closer
    #   (extra tricycle haul + extra track risk/clearing) CANNOT exceed mc_ref_100m (otherwise they'd back up to the hard road!),
    #   and the marginal cost of NOT moving 100m further in MUST be >= mc_ref_100m (otherwise they'd push further in!).
    #   Therefore, AT THE INTERIOR BOUNDARY OF UNFOLDED TRACKS, EFFECTIVE MARGINAL TRICYCLE + TRACK COST IS PINNED RIGHT AROUND mc_ref_100m!
    #   Let's also isolate the FIXED setup/rent hurdle R_pad from site-day tonnage heterogeneity (small vs large jobs!).

    # --- 3. REVEALED-PREFERENCE INVERSION OF PAD LAND RENT / CLEARING PREMIUM R_pad ---
    # Key Identification 3A: Job-Size Scaling (Small tonnage site-day vs Large tonnage site-day!)
    # Fixed pad rent / setup R_pad (RMB/site-day) is amortized over Q_day tons: R_pad / Q_day.
    # Therefore, LARGER jobs (high tons_day) are MORE willing to pay R_pad to open a closer temporary pad (shorter range_m, higher push_tricycle_pct)!
    # Controlling for road_far_hard_m, dh_m, slope_far:
    #   How much shorter is range_m for large jobs (Q >= p75) vs small jobs (Q <= p25)?
    #   The UAV cost saved by a large job vs small job pins the fixed pad-rent / setup hurdle R_pad!
    sd_q = sd_work[(sd_work["road_far_hard_m"] >= 150.0) & (sd_work["road_far_hard_m"] <= 900.0)].copy()
    sd_q["log_tons"] = np.log(np.maximum(sd_q["tons_day"], 0.3))
    sd_q["is_tea_crop"] = ((sd_q["tea_share"].fillna(0) > 0.05) | (sd_q["wc_crop"].fillna(0) > 0.05)).astype(float)
    sd_q["is_built"] = (sd_q["wc_built"].fillna(0) > 0.02).astype(float)
    sd_q["high_rent_land"] = ((sd_q["is_tea_crop"] > 0) | (sd_q["is_built"] > 0)).astype(float)

    # OLS: range_m ~ road_far_hard_m + road_far_unpaved_m + slope_far + |dh_m| + log_tons + is_tea_crop + is_built
    Xq = np.column_stack([
        np.ones(len(sd_q)),
        sd_q["road_far_hard_m"].to_numpy(float),
        sd_q["road_far_unpaved_m"].fillna(200.0).to_numpy(float),
        sd_q["slope_far"].fillna(20.0).to_numpy(float),
        np.abs(sd_q["dh_m"].fillna(0.0).to_numpy(float)),
        sd_q["log_tons"].to_numpy(float),
        sd_q["is_tea_crop"].to_numpy(float),
        sd_q["is_built"].to_numpy(float),
    ])
    yq = sd_q["range_m"].to_numpy(float)
    bq, *_ = np.linalg.lstsq(Xq, yq, rcond=None)
    resid_q = yq - Xq @ bq
    s2 = float(np.sum(resid_q ** 2) / max(len(yq) - Xq.shape[1], 1))
    cov_q = s2 * np.linalg.pinv(Xq.T @ Xq)
    se_q = np.sqrt(np.maximum(np.diag(cov_q), 0.0))
    print(f"Land cover counts in sd_q (n={len(sd_q)}): tea_crop={int(sd_q['is_tea_crop'].sum())}, built={int(sd_q['is_built'].sum())}", flush=True)

    # Also test P(push_tricycle_pad) vs log_tons & high_rent_land
    yp = (sd_q["road_base_hard_m"] > 30.0).astype(float).to_numpy()
    bp, *_ = np.linalg.lstsq(Xq, yp, rcond=None)

    # Compute implied rent premium from tea/crop/built avoidance:
    # If tea/crop increases UAV range by delta_d_tea meters (or built increases by delta_d_built meters),
    # operators willingly pay extra UAV cost = (delta_d / 100) * mc_ref_100m RMB/ton, or * med_tons_day RMB/site-day!
    med_tons = float(sd_q["tons_day"].median())
    mean_tons = float(sd_q["tons_day"].mean())
    q25_tons = float(sd_q["tons_day"].quantile(0.25))
    q75_tons = float(sd_q["tons_day"].quantile(0.75))

    # Fixed rent / setup hurdle implied by job-size elasticity:
    # Moving from q25_tons to q75_tons changes range_m by b_log_tons * ln(q75/q25) meters.
    # For a job of size Q_med, the UAV cost differential across small vs large jobs bounds the fixed pad setup+rent hurdle:
    delta_d_size = float(-bq[5] * math.log(q75_tons / max(q25_tons, 0.2)))
    delta_d_tea = float(bq[6])
    delta_d_built = float(bq[7])

    # 3B: Integer-lap cliff revealed lower bound in Fujian (from pad_counterfactual.json!)
    pc = json.loads(PAD_CF.read_text(encoding="utf-8"))
    cliff_bounds = []
    for s in pc.get("sites", []):
        # Check how much profit/ton or profit/day is left on the table by NOT moving Pad A 30-50m closer
        b = s.get("baseline_500hz_verified_rl", {})
        c_opt = s.get("move_to_cliff_500hz") or s.get("optimal_move") or s.get("best_move")
        # Inspect keys cleanly
        for k in s:
            if "move" in k or "cliff" in k or "gain" in k:
                pass
        cliff_bounds.append({k: v for k, v in s.items() if k in ("site_id", "label_cn", "d0_m", "delta_d_to_cliff_m", "gain_pph_yuan", "gain_yuan_per_ton", "gain_per_day_yuan")})

    # Direct empirical check on Fujian site-days sitting in the 3->4 lap cliff danger zone (range_m 310-370m):
    cliff_zone = sd_work[(sd_work["range_m"] >= 310.0) & (sd_work["range_m"] <= 370.0)]
    # Moving Pad A 40m closer saves ~40/100 * mc_ref_100m continuous + ~10-15 RMB/ton discrete cliff jump (~18-22 RMB/ton total on cliff sites)
    # Wait: let's compute exact continuous + cliff savings on Fujian site-days!
    cont_saving_40m_yuan_t = 0.40 * mc_ref_100m
    # From pad_counterfactual.json, check exact cliff savings if present
    pc_site_gains = []
    for s in pc.get("sites", []):
        # extract any numeric gain fields
        row = {"site_id": s.get("site_id"), "d0_m": s.get("d0_m")}
        for k, v in s.items():
            if isinstance(v, dict) and ("delta_d_m" in v or "profit_per_hour" in v or "net_profit_yuan" in v):
                row[k] = {kk: vv for kk, vv in v.items() if kk in ("delta_d_m", "d_new_m", "n_laps", "profit_per_hour", "yuan_per_ton", "gain_pph_yuan", "daily_gain_yuan", "payback_sorties")}
        pc_site_gains.append(row)

    # Also inspect site-level multi-day tonnage (how many total tons are hauled through ONE Pad A over its entire lifetime!)
    site_life = fj.groupby("site_id").agg(
        n_days=("date", "nunique"),
        n_sorties=("record_id", "count"),
        tons_total=("ton_sortie", "sum"),
        range_m=("range_m", "median"),
        road_base_hard_m=("road_base_hard_m", "median"),
    )
    site_life = site_life[site_life["n_sorties"] >= 5]

    out = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_fujian_sorties": int(len(fj)),
        "n_active_site_days": int(len(sd_work)),
        "n_active_sites": int(len(site_life)),
        "site_tonnage_scale": {
            "site_day_tons_median": round(med_tons, 2),
            "site_day_tons_mean": round(mean_tons, 2),
            "site_day_tons_p25": round(q25_tons, 2),
            "site_day_tons_p75": round(q75_tons, 2),
            "site_lifetime_days_median": round(float(site_life["n_days"].median()), 1),
            "site_lifetime_tons_median": round(float(site_life["tons_total"].median()), 2),
            "site_lifetime_tons_mean": round(float(site_life["tons_total"].mean()), 2),
        },
        "mujoco_500hz_marginal_uav_cost": mc_uav,
        "fujian_pad_placement_regimes": regimes,
        "tricycle_switching_curve": switch_curve,
        "tricycle_marginal_inversion": {
            "eng_table4_fixed_yuan_t": eng_tri_fixed_yuan_t,
            "eng_table4_marginal_yuan_t_100m": eng_tri_mc_100m,
            "eng_table4_marginal_yuan_t_km": eng_tri_mc_100m * 10.0,
            "interior_split_d_range_per_d_roadfar": round(share_uav_margin, 3),
            "interior_split_d_tri_per_d_roadfar": round(share_tri_margin, 3),
            "implied_effective_tricycle_plus_track_mc_yuan_t_100m_range": [
                round(eng_tri_mc_100m, 2),
                round(mc_ref_100m, 2),
            ],
            "implied_uav_mc_human_yuan_t_100m": round(mc_ref_100m, 2),
            "implied_uav_mc_rl_yuan_t_100m": round(mc_rl_100m, 2),
        },
        "land_rent_and_setup_ols": {
            "n_obs_site_days": int(len(sd_q)),
            "coef_road_far_hard_m": round(float(bq[1]), 4),
            "coef_log_tons_m": round(float(bq[5]), 2),
            "se_log_tons_m": round(float(se_q[5]), 2),
            "coef_tea_crop_avoidance_m": round(float(bq[6]), 2),
            "se_tea_crop_avoidance_m": round(float(se_q[6]), 2),
            "coef_built_avoidance_m": round(float(bq[7]), 2),
            "se_built_avoidance_m": round(float(se_q[7]), 2),
            "coef_push_tricycle_on_log_tons": round(float(bp[5]), 4),
            "coef_push_tricycle_on_tea_crop": round(float(bp[6]), 4),
            "implied_tea_crop_rent_premium_yuan_t": round(max(0.0, delta_d_tea) / 100.0 * mc_ref_100m, 2),
            "implied_tea_crop_rent_premium_yuan_day": round(max(0.0, delta_d_tea) / 100.0 * mc_ref_100m * mean_tons, 1),
            "implied_tea_crop_rent_premium_yuan_site": round(max(0.0, delta_d_tea) / 100.0 * mc_ref_100m * float(site_life["tons_total"].mean()), 1),
            "implied_built_rent_premium_yuan_t": round(max(0.0, delta_d_built) / 100.0 * mc_ref_100m, 2),
            "implied_built_rent_premium_yuan_day": round(max(0.0, delta_d_built) / 100.0 * mc_ref_100m * mean_tons, 1),
            "delta_d_large_vs_small_job_m": round(delta_d_size, 1),
            "implied_pad_fixed_hurdle_yuan_day": round(abs(delta_d_size) / 100.0 * mc_ref_100m * med_tons, 1),
        },
        "pad_counterfactual_cliff_summary": pc_site_gains[:6],
    }
    # Compare Fujian vs Sichuan pad placement regimes & implied rent/tricycle parameters!
    prov_comp = {}
    for pname in ["福建省", "四川省", "江西省"]:
        sub_p = df[
            (df["province_name"] == pname)
            & (df["range_m"].notna()) & (df["range_m"] >= 30.0) & (df["range_m"] <= 1500.0)
            & (df["road_base_hard_m"].notna()) & (df["road_far_hard_m"].notna())
        ].copy()
        if len(sub_p) < 100:
            continue
        sub_p["ton_sortie"] = sub_p["net_payload_kg"].fillna(sub_p["payload_kg"]).clip(0, 1000) / 1000.0
        sdp = sub_p.groupby("site_day_id").agg(
            n=("record_id", "count"), tons=("ton_sortie", "sum"),
            range_m=("range_m", "median"), dh=("dh_m", "median"),
            r_bh=("road_base_hard_m", "median"), r_bu=("road_base_unpaved_m", "median"),
            r_fh=("road_far_hard_m", "median"), r_fu=("road_far_unpaved_m", "median"),
            tea=("tea_share", "median"), crop=("wc_crop", "median"),
        ).reset_index()
        sdp = sdp[(sdp["n"] >= 3) & (sdp["tons"] >= 0.5)]
        # Conditional on deep mountain (road_far_hard_m in [200, 800]): how often do crews push Pad A off hard road?
        deep = sdp[(sdp["r_fh"] >= 200.0) & (sdp["r_fh"] <= 800.0)]
        prov_comp[pname] = {
            "n_sorties": int(len(sub_p)),
            "n_site_days": int(len(sdp)),
            "med_tons_day": round(float(sdp["tons"].median()), 2),
            "med_range_m": round(float(sdp["range_m"].median()), 1),
            "med_road_far_hard_m": round(float(sdp["r_fh"].median()), 1),
            "med_road_base_hard_m": round(float(sdp["r_bh"].median()), 1),
            "on_hard_road_pct": round(100.0 * float((sdp["r_bh"] <= 25.0).mean()), 1),
            "deep_mtn_n": int(len(deep)),
            "deep_mtn_push_off_hard_pct": round(100.0 * float((deep["r_bh"] > 30.0).mean()), 1) if len(deep) else 0.0,
            "deep_mtn_med_range_m": round(float(deep["range_m"].median()), 1) if len(deep) else 0.0,
            "deep_mtn_med_tri_leg_m": round(float(deep["r_bh"].median()), 1) if len(deep) else 0.0,
            "tea_crop_site_pct": round(100.0 * float(((sdp["tea"].fillna(0) > 0.05) | (sdp["crop"].fillna(0) > 0.05)).mean()), 1),
        }

    out["province_pad_selection_comparison"] = prov_comp
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
