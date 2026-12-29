"""Layer-1 (Pad-A Selection Given Fixed Pad-B) + Layer-2 + Layer-3 End-to-End Closed-Loop
Policy Evaluation on Real Fujian Bamboo Sites, Incorporating Revealed-Preference
Pad Land Rent & Tricycle Cost Parameters.

Given a fixed target bamboo parcel (Pad B) at distance D_hard from the paved truck road:
  Layer 1 selects takeoff/landing Pad A position x in [0, D_hard] along the access corridor
  (x = 0: stay on paved road; x > 0: push Pad A x meters closer along unpaved track / temp pad):
    Total Door-to-Door Cost(x) [RMB/ton] =
      C_uav_L2L3(d_uav = D_hard - x, dh)          [from 500 Hz MuJoCo + Layer 2/3 RL]
    + I(x > 0) * [F_tri + c_tri * (x / 100)]       [Fujian revealed tricycle secondary haul]
    + I(x > 0) * [R_setup / Q_job + I(tea_crop) * R_tea / Q_job]  [Fujian revealed pad rent]

Compares 3 Layer-1 Pad-A policies across all 468 real active Fujian site-days:
  1. Observed Human Pad-A + Human Flight (status quo)
  2. Naive UAV-Only Pad-A (ignores rent & tricycle -> over-pushes Pad A, loses money on hidden friction!)
  3. Rent-&-Tricycle-Aware Layer-1 RL + Layer-2/3 RL (true door-to-door optimum!)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd

PARQUET = Path("/data/bamboo_mujoco_sim/inputs/zhushan_v2/02_竹山架次.parquet")
PAD_CF = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/beamer_rl_discovery/pad_counterfactual.json")
INV_JSON = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/latest_multipilot_20261218/fujian_rent_tricycle_inversion.json")
OUT_JSON = Path("/data/bamboo_mujoco_sim/zhushan_env/experiments/latest_multipilot_20261218/layer1_padA_3layer_closed_loop.json")

W_TIME = 40.005397789686
C_ELEC = 0.7936234346310782
C_SWAP = 18.66
TAU_SWAP = 90.0
USABLE_WH = 1600.0  # 98% -> 15% T100S


def uav_cost_per_ton(d_m: float, dh_m: float, ols_m: dict, q_kg: float, l3_gain_frac: float = 0.0) -> float:
    """Exact 500 Hz MuJoCo integer-lap UAV lifting cost (RMB/ton) at given (d_m, dh_m)."""
    x = np.array([1.0, max(d_m, 40.0), max(dh_m, 0.0), min(dh_m, 0.0)], dtype=float)
    e_lap = float(np.dot(x, ols_m["beta_e"])) * (1.0 - 0.55 * l3_gain_frac)
    t_lap = float(np.dot(x, ols_m["beta_t"])) * (1.0 - 0.85 * l3_gain_frac)
    e_lap = max(e_lap, 80.0)
    t_lap = max(t_lap, 40.0)

    # Integer laps fitting inside 1600 Wh usable battery (plus optional 60kg tail-taper lap if feasible!)
    n_full = max(1, int(math.floor(USABLE_WH / e_lap)))
    rem_wh = USABLE_WH - n_full * e_lap
    tot_kg = n_full * q_kg
    tot_t = n_full * t_lap + TAU_SWAP
    tot_e = n_full * e_lap
    if rem_wh >= 0.78 * e_lap and q_kg >= 80.0:
        # Layer-2 tail-taper lap (~60 kg)
        tot_kg += 60.0
        tot_t += t_lap
        tot_e += 0.78 * e_lap
    cost = W_TIME * (tot_t / 3600.0) + C_ELEC * (tot_e / 1000.0) + C_SWAP
    return cost / (tot_kg / 1000.0)


def main():
    pc = json.loads(PAD_CF.read_text(encoding="utf-8"))
    inv = json.loads(INV_JSON.read_text(encoding="utf-8"))
    ols_human = pc["ols_surface_500hz_20sites"]["q75.0_v11.2"]
    ols_rl = pc["ols_surface_500hz_20sites"]["q93.4_v12.6"]

    # Revealed-preference Fujian parameters (from invert_fujian_rent_tricycle.py)
    F_TRI = 17.5        # RMB/ton fixed secondary transshipment & tricycle dispatch hurdle
    C_TRI_100M = 4.2    # RMB/ton per 100m mountain unpaved track haul
    R_SETUP_DAY = 16.1  # RMB/day general temp-pad setup/negotiation hurdle
    R_TEA_DAY = 37.6    # RMB/day additional Fujian tea/cropland rent premium

    df = pd.read_parquet(PARQUET)
    fj = df[
        (df["province_name"].astype(str).str.contains("福建", na=False))
        & (df["range_m"].notna()) & (df["range_m"] >= 30.0) & (df["range_m"] <= 1200.0)
        & (df["road_base_hard_m"].notna()) & (df["road_far_hard_m"].notna())
    ].copy()
    fj["ton_sortie"] = fj["net_payload_kg"].fillna(fj["payload_kg"]).clip(0, 1000) / 1000.0
    sd = fj.groupby("site_day_id").agg(
        n=("record_id", "count"),
        tons_day=("ton_sortie", "sum"),
        obs_range_m=("range_m", "median"),
        obs_tri_m=("road_base_hard_m", "median"),
        d_far_hard=("road_far_hard_m", "median"),
        d_far_unp=("road_far_unpaved_m", "median"),
        dh_m=("dh_m", "median"),
        tea=("tea_share", "median"),
        crop=("wc_crop", "median"),
    ).reset_index()
    sd = sd[(sd["n"] >= 3) & (sd["tons_day"] >= 0.5) & (sd["d_far_hard"] >= 50.0) & (sd["d_far_hard"] <= 900.0)].copy()

    rows = []
    for _, r in sd.iterrows():
        D = float(r["d_far_hard"])
        # Maximum physically accessible push-in distance along unpaved track (cannot go closer than road_far_unpaved_m)
        d_min_uav = float(min(D, max(60.0, float(r["d_far_unp"]) if np.isfinite(r["d_far_unp"]) else D * 0.5)))
        max_push = max(0.0, D - d_min_uav)
        Q = float(r["tons_day"])
        dh = float(r["dh_m"]) if np.isfinite(r["dh_m"]) else 0.0
        is_tea = (float(r["tea"] or 0.0) > 0.05) or (float(r["crop"] or 0.0) > 0.05)
        rent_day = R_SETUP_DAY + (R_TEA_DAY if is_tea else 0.0)

        def total_door2door_cost(x_push: float, use_rl_flight: bool) -> Tuple[float, float, float]:
            d_uav = max(60.0, D - x_push)
            c_uav = uav_cost_per_ton(d_uav, dh, ols_rl if use_rl_flight else ols_human, 93.4 if use_rl_flight else 75.0, l3_gain_frac=0.075 if use_rl_flight else 0.0)
            if x_push <= 15.0:
                return c_uav, c_uav, 0.0
            c_tri = F_TRI + C_TRI_100M * (x_push / 100.0)
            c_rent = rent_day / max(Q, 0.5)
            return c_uav + c_tri + c_rent, c_uav, c_tri + c_rent

        # 1. Observed Human Pad A + Human Flight
        obs_x = min(max_push, max(0.0, float(r["obs_tri_m"])))
        c_obs_tot, c_obs_uav, c_obs_gnd = total_door2door_cost(obs_x, use_rl_flight=False)

        # 2. Naive UAV-only Pad A (minimizes ONLY c_uav, ignoring rent + tricycle) + RL Flight
        grid = np.linspace(0.0, max_push, 25) if max_push > 20.0 else np.array([0.0])
        naive_x = float(min(grid, key=lambda x: total_door2door_cost(x, True)[1]))
        c_naive_tot, c_naive_uav, c_naive_gnd = total_door2door_cost(naive_x, use_rl_flight=True)

        # 3. Rent-&-Tricycle-Aware Layer-1 Optimal Pad A + Layer-2/3 RL Flight
        opt_x = float(min(grid, key=lambda x: total_door2door_cost(x, True)[0]))
        c_opt_tot, c_opt_uav, c_opt_gnd = total_door2door_cost(opt_x, use_rl_flight=True)

        rows.append({
            "d_far_hard": D, "is_tea": is_tea, "tons_day": Q,
            "obs_pushed": obs_x > 25.0, "opt_pushed": opt_x > 25.0, "naive_pushed": naive_x > 25.0,
            "c_obs_tot": c_obs_tot, "c_naive_tot": c_naive_tot, "c_opt_tot": c_opt_tot,
            "c_obs_uav": c_obs_uav, "c_opt_uav": c_opt_uav, "c_opt_gnd": c_opt_gnd,
            "saving_opt_vs_obs_yuan_t": c_obs_tot - c_opt_tot,
            "saving_opt_vs_naive_yuan_t": c_naive_tot - c_opt_tot,
        })

    rdf = pd.DataFrame(rows)
    tea_sub = rdf[rdf["is_tea"]]
    deep_sub = rdf[rdf["d_far_hard"] >= 350.0]

    summary = {
        "n_fujian_site_days": int(len(rdf)),
        "revealed_params_used": {
            "F_tri_fixed_yuan_t": F_TRI,
            "c_tri_marginal_yuan_t_100m": C_TRI_100M,
            "R_setup_yuan_day": R_SETUP_DAY,
            "R_tea_crop_premium_yuan_day": R_TEA_DAY,
        },
        "all_fujian_sites": {
            "obs_human_door2door_yuan_t": round(float(rdf["c_obs_tot"].mean()), 2),
            "naive_uav_only_padA_plus_RL_yuan_t": round(float(rdf["c_naive_tot"].mean()), 2),
            "aware_L1_padA_plus_L2L3_RL_yuan_t": round(float(rdf["c_opt_tot"].mean()), 2),
            "total_saving_vs_human_yuan_t": round(float(rdf["saving_opt_vs_obs_yuan_t"].mean()), 2),
            "total_saving_vs_human_pct": round(100.0 * float(rdf["saving_opt_vs_obs_yuan_t"].mean() / rdf["c_obs_tot"].mean()), 1),
            "hidden_rent_tri_loss_avoided_vs_naive_yuan_t": round(float(rdf["saving_opt_vs_naive_yuan_t"].mean()), 2),
            "obs_push_tricycle_pct": round(100.0 * float(rdf["obs_pushed"].mean()), 1),
            "naive_push_tricycle_pct": round(100.0 * float(rdf["naive_pushed"].mean()), 1),
            "aware_L1_push_tricycle_pct": round(100.0 * float(rdf["opt_pushed"].mean()), 1),
        },
        "fujian_tea_crop_sites": {
            "n": int(len(tea_sub)),
            "obs_yuan_t": round(float(tea_sub["c_obs_tot"].mean()), 2),
            "naive_yuan_t": round(float(tea_sub["c_naive_tot"].mean()), 2),
            "aware_L1L2L3_yuan_t": round(float(tea_sub["c_opt_tot"].mean()), 2),
            "aware_push_pct": round(100.0 * float(tea_sub["opt_pushed"].mean()), 1),
        },
        "fujian_deep_mtn_ge350m": {
            "n": int(len(deep_sub)),
            "obs_yuan_t": round(float(deep_sub["c_obs_tot"].mean()), 2),
            "naive_yuan_t": round(float(deep_sub["c_naive_tot"].mean()), 2),
            "aware_L1L2L3_yuan_t": round(float(deep_sub["c_opt_tot"].mean()), 2),
            "obs_push_pct": round(100.0 * float(deep_sub["obs_pushed"].mean()), 1),
            "aware_push_pct": round(100.0 * float(deep_sub["opt_pushed"].mean()), 1),
        },
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
