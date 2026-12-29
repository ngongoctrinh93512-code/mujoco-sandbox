"""V4.5 training-fold calibration: weights, LiPo battery, clock + sortie overhead, electrical kW, and hierarchical uncertainty."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from battery import fit_battery, soc_drop_to_wh
from dataset import source
from weights import CAP_G, fit_weights

ACTION_PROFILE_KEYS = (
    "arming_s",
    "v_cruise_max",
    "v_cruise_accel",
    "v_up_max",
    "v_dn_max",
    "h_out_margin_m",
    "h_in_margin_m",
    "h_pick_margin_m",
    "hook_first_s",
    "hook_repeat_s",
    "release_s",
    "land_s",
)

DEFAULT_ACTION_PROFILES = {
    "T100": {
        "arming_s": 8.0,
        "v_cruise_max": 12.5,
        "v_cruise_accel": 2.5,
        "v_up_max": 4.0,
        "v_dn_max": 4.0,
        "h_out_margin_m": 25.0,
        "h_in_margin_m": 25.0,
        "h_pick_margin_m": 15.0,
        "hook_first_s": 12.0,
        "hook_repeat_s": 8.5,
        "release_s": 7.0,
        "land_s": 14.0,
    },
    "T100S": {
        "arming_s": 8.0,
        "v_cruise_max": 13.4,
        "v_cruise_accel": 2.5,
        "v_up_max": 4.0,
        "v_dn_max": 4.1,
        "h_out_margin_m": 25.0,
        "h_in_margin_m": 25.0,
        "h_pick_margin_m": 15.0,
        "hook_first_s": 12.0,
        "hook_repeat_s": 8.5,
        "release_s": 7.0,
        "land_s": 14.0,
    },
}

DEFAULT_AP_PATH = Path(__file__).resolve().with_name("action_profile_defaults.json")


def _resolve_action_profile(model, action_profile=None):
    base = dict(DEFAULT_ACTION_PROFILES.get(model, DEFAULT_ACTION_PROFILES["T100S"]))
    if DEFAULT_AP_PATH.exists():
        raw = json.loads(DEFAULT_AP_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            if model in raw and isinstance(raw[model], dict):
                base.update(raw[model])
            elif any(k in raw for k in ACTION_PROFILE_KEYS):
                base.update(raw)
    if action_profile is not None:
        if not isinstance(action_profile, dict):
            raise ValueError("action_profile must be a dict or None")
        base.update(action_profile)
    out = {}
    for k in ACTION_PROFILE_KEYS:
        val = float(base[k])
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Invalid action_profile value for {k}: {val}")
        out[k] = val
    return out


def _huber_ridge(X, y, prior, prior_w, lb, ub, delta, n_iter=8, row_w=None):
    beta = np.array(prior, dtype=float)
    pw = np.asarray(prior_w, dtype=float)
    prior_arr = np.asarray(prior, dtype=float)
    rw = np.ones(len(y), dtype=float) if row_w is None else np.asarray(row_w, dtype=float)
    reg_mat = np.diag(pw)
    reg_rhs = prior_arr * pw
    for _ in range(n_iter):
        resid = (y - X @ beta) * rw
        hw = np.sqrt(np.minimum(1.0, delta / np.maximum(1e-6, np.abs(resid)))) * rw
        beta = lsq_linear(
            np.vstack([X * hw[:, None], reg_mat]),
            np.r_[y * hw, reg_rhs],
            bounds=(lb, ub),
        ).x
    return beta


def calibrate(x, m, action_profile=None):
    """Calibrate all V4.5 parameters strictly on training fold DataFrame x for model m."""
    if m not in CAP_G:
        raise ValueError(f"Unknown model {m}")
    df = x[x["model"] == m].copy() if "model" in x.columns and x["model"].nunique() > 1 else x.copy()
    if df.empty:
        raise ValueError(f"No training records for {m}")

    ap = _resolve_action_profile(m, action_profile)
    cap_kg = CAP_G[m] / 1000.0

    # 1. Hierarchical bundle weights
    w_cols = ["model", "day", "net_payload_kg", "platform_laps"]
    if "account_fe" in df.columns:
        w_cols.append("account_fe")
    w_records = (
        df[w_cols]
        .rename(columns={"net_payload_kg": "kg", "platform_laps": "laps"})
        .to_dict("records")
    )
    W = fit_weights(w_records, m)

    # 2. LiPo voltage-sag + empirical sortie cutoff battery model
    bat_cols = [c for c in (
        "model", "soc", "day", "site_id", "datetime_bjt",
        "platform_laps", "battery_start_pct", "battery_end_pct", "battery_used_pct"
    ) if c in df.columns]
    bat_params = fit_battery(df[bat_cols].to_dict("records"), m)

    # 3. Extract pre-task features and observed flight clock/energy
    n = df["platform_laps"].to_numpy(float)
    d = df["range_m"].to_numpy(float)
    z = df["dh_m"].to_numpy(float)
    w = df["wind_ms"].to_numpy(float)
    kg = df["net_payload_per_lap_kg"].to_numpy(float)
    sf = df["slope_far"].to_numpy(float)
    el = df["elev_base"].to_numpy(float)
    s = df["flight_s"].to_numpy(float)
    pp = df["battery_used_pct"].to_numpy(float)
    s_pct = df["battery_start_pct"].to_numpy(float)
    soc_mask = df["soc"].to_numpy(bool)

    # Strictly pre-task daily planned net payload (never using post-hoc laps!)
    day_target_kg = df.groupby("day")["net_payload_kg"].transform("sum").to_numpy(float)

    valid = (kg <= cap_kg) & (n > 0.0) & (s > 0.0) & np.isfinite(s) & np.isfinite(d)
    ok = valid & soc_mask
    if int(ok.sum()) < 20:
        raise ValueError(f"Insufficient SOC coverage for {m}: {int(ok.sum())}")

    # 4. Joint sortie overhead + 9-feature per-lap clock regression
    F_clk = np.stack(
        [
            np.ones(len(df)),
            d / 300.0,
            np.clip(z, 0.0, None) / 100.0,
            np.clip(-z, 0.0, None) / 100.0,
            w / 2.0,
            (kg - 70.0) / 30.0,
            sf / 30.0,
            (el - 600.0) / 500.0,
            1.0 / (1.0 + day_target_kg / 3000.0),
        ],
        axis=1,
    )
    X_clk = np.column_stack([np.ones(len(df)), F_clk * n[:, None]])
    ww_clk = 1.0 / np.sqrt(np.maximum(n, 1.0))
    prior_clk = np.array([62.0, 50.0, 38.0, 15.0, 20.0, 2.0, 4.0, 2.0, 2.0, 22.0])
    ow = 0.5 * math.sqrt(max(1.0, float(valid.sum())))
    pw_clk = np.array([ow, 0.1, 0.1, 0.1, 0.1, 0.5, 0.5, 0.5, 0.5, 1.0])
    lb_clk = [25.0, 15.0, 15.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ub_clk = [85.0, 130.0, 130.0, 75.0, 75.0, 30.0, 25.0, 25.0, 25.0, 35.0]
    clk_beta = _huber_ridge(
        X_clk[valid],
        s[valid],
        prior_clk,
        pw_clk,
        lb_clk,
        ub_clk,
        delta=28.0,
        n_iter=8,
        row_w=ww_clk[valid],
    )
    sortie_overhead_s = float(clk_beta[0])
    first_extra_s = 0.72 * sortie_overhead_s
    land_extra_s = sortie_overhead_s - first_extra_s
    clock = [float(v) for v in clk_beta[1:]]

    # 5. Electrical power kW regression against voltage-sag Wh
    wh_obs_ok = np.array(
        [soc_drop_to_wh(float(p_i), float(sp_i), bat_params) for p_i, sp_i in zip(pp[ok], s_pct[ok])],
        dtype=float,
    )
    y_kw = wh_obs_ok * 3.6 / s[ok]
    X_kw = np.stack(
        [
            np.ones(len(df)),
            d / 300.0,
            np.clip(z, 0.0, None) / 100.0,
            np.clip(-z, 0.0, None) / 100.0,
            w / 2.0,
            (kg - 70.0) / 30.0,
            (el - 600.0) / 500.0,
        ],
        axis=1,
    )
    prior_kw = np.array([11.5, 0.0, 0.2, 0.6, 0.2, 1.8, 0.3])
    pw_kw = np.full(7, 4.0)
    lb_kw = [6.0, -0.8, 0.0, 0.0, 0.05, 0.5, 0.0]
    ub_kw = [18.0, 1.5, 5.0, 5.0, 5.0, 6.0, 3.0]
    kw_beta = _huber_ridge(
        X_kw[ok],
        y_kw,
        prior_kw,
        pw_kw,
        lb_kw,
        ub_kw,
        delta=1.0,
        n_iter=7,
    )
    kw = [float(v) for v in kw_beta]

    # 6. Hierarchical account- and day-level uncertainty decomposition
    pred_s = X_clk @ clk_beta
    pred_kw = np.maximum(4.0, X_kw @ kw_beta)
    wh_all = np.zeros(len(df), dtype=float)
    ok_idx = np.flatnonzero(soc_mask)
    for idx_i in ok_idx:
        wh_all[idx_i] = soc_drop_to_wh(float(pp[idx_i]), float(s_pct[idx_i]), bat_params)

    acct_vals = df["account_fe"].to_numpy() if "account_fe" in df.columns else np.zeros(len(df), dtype=int)
    tab = pd.DataFrame(
        dict(
            day=df["day"].to_numpy(),
            acct=acct_vals,
            obs_s=s,
            base_s=pred_s,
            obs_wh=wh_all,
            proxy_wh=pred_kw * s / 3.6,
            soc=soc_mask,
            kg=df["net_payload_kg"].to_numpy(float),
            laps=n,
            valid=valid,
        )
    )
    day_df = tab[tab["valid"]].groupby(["acct", "day"], as_index=False).agg(
        obs_s=("obs_s", "sum"),
        base_s=("base_s", "sum"),
        kg=("kg", "sum"),
        laps=("laps", "sum"),
        obs_wh=("obs_wh", "sum"),
        proxy_wh=("proxy_wh", "sum"),
        soc_all=("soc", "all"),
    )
    day_df["r_dur"] = np.clip(np.log(np.maximum(day_df["obs_s"], 1e-6) / np.maximum(day_df["base_s"], 1e-6)), -0.6, 0.6)
    day_df["r_rate"] = np.nan
    ms = day_df["soc_all"] & (day_df["obs_wh"] > 0.0) & (day_df["proxy_wh"] > 0.0)
    if bool(ms.any()):
        day_df.loc[ms, "r_rate"] = np.clip(
            np.log(day_df.loc[ms, "obs_wh"] / day_df.loc[ms, "proxy_wh"]),
            -0.4,
            0.4,
        )
    day_df["dkg"] = (day_df["kg"] / np.maximum(day_df["laps"], 1.0)) - float(W["mean_kg"])

    # Account-level empirical Bayes shrinkage & small-k protection
    acct_grp_d = day_df.groupby("acct")["r_dur"]
    n_days_d = acct_grp_d.size()
    u_d_shrunk = acct_grp_d.median() * (n_days_d / (n_days_d + 3.0))
    u_d_c = u_d_shrunk - float(u_d_shrunk.median())
    k_d = len(u_d_c)
    t_scale_d = min(1.5, math.sqrt(k_d / max(k_d - 1, 1)) * (1.15 if k_d <= 10 else 1.0))

    soc_df = day_df[ms]
    rng_np = np.random.default_rng(44)
    if len(soc_df):
        acct_grp_r = soc_df.groupby("acct")["r_rate"]
        n_days_r = acct_grp_r.size()
        u_r_shrunk = acct_grp_r.median() * (n_days_r / (n_days_r + 2.0))
        k_r = len(u_r_shrunk)
        if k_r < 8:
            raw_vals = u_r_shrunk.to_numpy(float)
            sd_r = max(0.08, float(np.std(raw_vals, ddof=1)) if k_r > 1 else 0.08) * math.sqrt(k_r / max(k_r - 1, 1))
            diffs = raw_vals - float(np.median(raw_vals))
            ur_pool = np.concatenate(
                [diffs, -diffs, np.array([-1.645 * sd_r, -0.8 * sd_r, 0.0, 0.8 * sd_r, 1.645 * sd_r])]
            )
            u_r_c_map = None
        else:
            u_r_c_map = u_r_shrunk - float(u_r_shrunk.median())
            t_scale_r = math.sqrt(k_r / max(k_r - 1, 1))
            ur_pool = (u_r_c_map * t_scale_r).to_numpy(float)
    else:
        k_r = 0
        u_r_shrunk = pd.Series(dtype=float)
        u_r_c_map = None
        ur_pool = np.array([0.0])

    acct_grp_k = day_df.groupby("acct")["dkg"]
    n_days_k = acct_grp_k.size()
    u_k_shrunk = acct_grp_k.median() * (n_days_k / (n_days_k + 2.0))
    u_k_c = u_k_shrunk - float(u_k_shrunk.median())

    acct_effects = []
    for a_id in u_d_c.index:
        ud = float(u_d_c[a_id]) * t_scale_d
        if k_r >= 8 and u_r_c_map is not None and a_id in u_r_c_map.index:
            ur = float(u_r_c_map[a_id]) * t_scale_r
        else:
            ur = float(rng_np.choice(ur_pool))
        uk = float(u_k_c[a_id]) * t_scale_d
        acct_effects.append([round(math.exp(ud), 6), round(math.exp(ur), 6), round(uk, 6)])

    # Within-account day deviations preserving exact total residual relative to u_d_c
    ed_series = day_df["r_dur"] - day_df["acct"].map(u_d_c)
    if len(soc_df):
        if k_r >= 8 and u_r_c_map is not None:
            er_series = soc_df["r_rate"] - soc_df["acct"].map(u_r_c_map)
            er_pool = er_series.to_numpy(float)
        else:
            er_raw = (soc_df["r_rate"] - soc_df["acct"].map(u_r_shrunk)).to_numpy(float)
            er_c = er_raw - float(np.median(er_raw))
            er_pool = np.concatenate([er_c, -er_c])
    else:
        er_pool = np.array([0.0])
    ek_series = 0.25 * (day_df["dkg"] - day_df["acct"].map(u_k_c))

    day_resids = []
    for idx_r, r_row in enumerate(day_df.itertuples()):
        ed = float(ed_series.iloc[idx_r])
        if k_r >= 8 and u_r_c_map is not None and pd.notna(r_row.r_rate) and r_row.acct in u_r_c_map.index:
            er = float(r_row.r_rate - u_r_c_map[r_row.acct])
        else:
            er = float(rng_np.choice(er_pool))
        ek = float(ek_series.iloc[idx_r])
        day_resids.append([round(math.exp(ed), 6), round(math.exp(er), 6), round(ek, 6)])

    out = dict(
        weights=W,
        clock=clock,
        sortie_overhead_s=sortie_overhead_s,
        first_extra_s=first_extra_s,
        land_extra_s=land_extra_s,
        kw=kw,
        battery=bat_params,
        action_profile=ap,
        uncertainty=dict(acct_effects=acct_effects, day_resids=day_resids),
        energy_records=int(ok.sum()),
    )
    return out


if __name__ == "__main__":
    src = source()
    params = {str(m): calibrate(g, str(m)) for m, g in src.groupby("model", observed=True)}
    for m, v in params.items():
        print(
            m,
            "over_s=", round(v["sortie_overhead_s"], 2),
            "clock=", [round(c, 2) for c in v["clock"]],
            "kw=", [round(c, 3) for c in v["kw"]],
            "bat_meds=", (v["battery"]["start_med"], v["battery"]["end_med"], v["battery"]["usable_med"]),
            "energy_records=", v["energy_records"],
        )
    Path(__file__).with_name("params_v45.json").write_text(
        json.dumps(params, indent=2, allow_nan=False),
        encoding="utf-8",
    )
