"""Independent integration targets from matched V2 logs. Evaluate first two 25m returns only."""
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STD_DIR = HERE.parent / "std"
DETAILS_DIR = Path("/data/zh_dji_session41/pilot/details")

from battery import wh_to_soc_drop
from calibrate import calibrate
from dataset import source
from simulate import cost, trace

try:
    from run_days import split
except ImportError:
    def split(g, acct, test):
        train = g[g.account_fe.ne(acct)]
        for k in ["site_id", "aircraft_fe", "pilot_fe"]:
            train = train[~train[k].isin(test[k])]
        for k in ["account_fe", "aircraft_fe", "site_id", "pilot_fe", "record_id"]:
            assert not set(train[k]) & set(test[k])
        return train


def _load_action_profile(model="T100S"):
    ap_path = HERE / "action_profile_defaults.json"
    if not ap_path.exists():
        return None
    raw = json.loads(ap_path.read_text())
    if isinstance(raw, dict) and model in raw and isinstance(raw[model], dict):
        return raw[model]
    return raw


def _loops(radius):
    out = []
    armed = False
    for i, r in enumerate(radius):
        if not armed and r >= 45.0:
            armed = True
        if armed and r <= 25.0:
            out.append(i)
            armed = False
    return out


def predict(r, p):
    wh0 = 0.0
    t0 = 0.0
    soc = 100.0
    out = []
    bat = p.get("battery")
    ap = p.get("action_profile")
    for i in range(2):
        extra = float(p["first_extra_s"]) if i == 0 else 0.0
        s, wh = cost(r, 70.0, p, target_kg=8000.0, extra=extra)
        soc_end = soc - wh_to_soc_drop(wh, soc, bat) if bat is not None else soc - wh / 21.525
        lap = dict(
            first=(i == 0),
            last=False,
            seconds=s,
            wh=wh,
            model="T100S",
            seed=44 + i,
            kg=70.0,
            soc_start=soc,
            soc_end=soc_end,
        )
        path = trace(lap, r, action_profile=ap, bat_params=bat)
        # Same definition as v43/repeat.py. No scaling to the observed flight clock.
        armed = False
        radius = 0.0
        for pt in path:
            radius = math.hypot(pt["x_m"], pt["y_m"])
            if radius >= 45.0:
                armed = True
            if armed and radius <= 25.0:
                break
        if not armed or radius > 25.0:
            raise ValueError("No matching simulated return")
        out.append((t0 + pt["t_s"], wh0 + pt["energy_wh"]))
        t0 = s - pt["t_s"]
        wh0 = wh - pt["energy_wh"]
        soc = soc_end
    return out


def _predict_first_lap(r, p):
    bat = p.get("battery")
    ap = p.get("action_profile")
    s, wh = cost(r, 70.0, p, target_kg=8000.0, extra=float(p["first_extra_s"]))
    soc_end = 100.0 - wh_to_soc_drop(wh, 100.0, bat) if bat is not None else 100.0 - wh / 21.525
    lap = dict(
        first=True,
        last=False,
        seconds=s,
        wh=wh,
        model="T100S",
        seed=44,
        kg=70.0,
        soc_start=100.0,
        soc_end=soc_end,
    )
    path = trace(lap, r, action_profile=ap, bat_params=bat)
    armed = False
    radius = 0.0
    for pt in path:
        radius = math.hypot(pt["x_m"], pt["y_m"])
        if radius >= 45.0:
            armed = True
        if armed and radius <= 25.0:
            break
    if not armed or radius > 25.0:
        return None, None
    return float(pt["t_s"]), float(pt["energy_wh"])


def _audit_one(item):
    f_str, pq_row, paired_codes = item
    if str(STD_DIR) not in sys.path:
        sys.path.insert(0, str(STD_DIR))
    from extract import parse, sub, signed, val

    f = Path(f_str)
    chk = json.loads(f.read_text())
    meta = json.loads(f.with_suffix(".json").read_text())
    code = "N" + chk["sha_playback"][:14]
    res = dict(
        record_id=f.stem,
        code=code,
        in_wh_pairs=(code in paired_codes),
        qc=chk.get("qc"),
        model=pq_row["model"],
        meta_model=meta.get("drone_type"),
        meta_laps=meta.get("delivery_work_lap"),
        pq_bms=bool(pq_row["battery_has_measurement"]),
        pq_soc_valid=bool(pq_row["soc"]),
        range_m=float(pq_row["range_m"]),
        dh_m=float(pq_row["dh_m"]),
        wind_ms=float(pq_row["wind_ms"]),
        elev_base=float(pq_row["elev_base"]),
        slope_far=float(pq_row["slope_far"]),
        t_ok=False,
        soc_ok=False,
        has_vi_valid=False,
        vi_valid_frac=0.0,
        ah_ok=False,
        gps_ok=False,
        return_count=0,
        obs_s=np.nan,
        obs_Wh=np.nan,
        obs_pp=np.nan,
        Ah_gap_pct=np.nan,
        lap1_vi_ok=False,
        first_s=np.nan,
        first_Wh=np.nan,
        audit_reason="",
    )
    if "offset" not in chk:
        res["audit_reason"] = "qc_not_verified" if res["qc"] != "verified" else "missing_offset"
        return res
    off = chk["offset"]
    p_raw = parse(f.with_suffix(".bin").read_bytes())[2]
    s_raw = parse(f.with_suffix(".std").read_bytes())[1][off:off + len(p_raw)]
    if len(p_raw) != len(s_raw) or not p_raw:
        res["audit_reason"] = "length_mismatch"
        return res

    data = []
    for u, v in zip(p_raw, s_raw):
        b = parse(u)
        a = parse(v)
        pos = sub(b, 2)
        bat = sub(a, 5)
        cur = val(bat, 2, None)
        data.append((
            val(sub(a, 1), 28),
            val(pos, 1),
            val(pos, 2),
            val(sub(b, 11), 2),
            val(bat, 1) / 1000.0,
            -signed(cur) / 1000.0 if cur is not None else np.nan,
            val(bat, 14) / 1000.0,
        ))
    z = np.array(data, float)
    z = z[np.r_[np.diff(z[:, 0].round(3)) > 0, True]]
    t, lon, lat, q, V, I, Ah = z.T

    t_ok = bool(np.isfinite(t).all() and len(t) > 1 and np.all(np.diff(t) > 0) and np.diff(t).max() <= 0.5)
    soc_ok = bool(np.isfinite(q).all() and (0.0 < q[0] <= 100.0) and (0.0 < q[-1] < q[0]))
    vi_mask = np.isfinite(V) & np.isfinite(I) & (V >= 20.0) & (V <= 80.0) & (I >= -100.0) & (I <= 1000.0)
    has_vi_valid = bool(vi_mask.all())
    vi_valid_frac = float(vi_mask.mean())
    ah_ok = bool(np.isfinite(Ah).all() and ((Ah > 0.0) & (Ah < 100.0)).all() and (Ah[0] > Ah[-1]))
    gps_ok = bool(np.isfinite(lon).all() and np.isfinite(lat).all())

    res.update(
        t_ok=t_ok,
        soc_ok=soc_ok,
        has_vi_valid=has_vi_valid,
        vi_valid_frac=vi_valid_frac,
        ah_ok=ah_ok,
        gps_ok=gps_ok,
    )

    edges = []
    if gps_ok:
        rr = np.hypot(
            (lon - lon[0]) * 111319.0 * np.cos(np.deg2rad(lat[0])),
            (lat - lat[0]) * 110900.0,
        )
        if np.isfinite(rr).all() and rr.max() <= 5000.0:
            edges = _loops(rr)
    res["return_count"] = len(edges)

    if t_ok and has_vi_valid:
        E_all = np.r_[0.0, np.cumsum(np.diff(t) * (V[1:] * I[1:] + V[:-1] * I[:-1]) * 0.5) / 3600.0]
        A_all = np.r_[0.0, np.cumsum(np.diff(t) * (I[1:] + I[:-1]) * 0.5) / 3600.0]
        res["obs_s"] = float(t[-1] - t[0])
        res["obs_Wh"] = float(E_all[-1])
        if soc_ok:
            res["obs_pp"] = float(q[0] - q[-1])
        if ah_ok and Ah[0] > Ah[-1]:
            res["Ah_gap_pct"] = float(100.0 * (A_all[-1] / (Ah[0] - Ah[-1]) - 1.0))

    if t_ok and len(edges) >= 1:
        i0 = edges[0]
        if bool(vi_mask[:i0 + 1].all()):
            t1 = t[:i0 + 1]
            v1 = V[:i0 + 1]
            c1 = I[:i0 + 1]
            e1 = np.sum(np.diff(t1) * (v1[1:] * c1[1:] + v1[:-1] * c1[:-1]) * 0.5) / 3600.0
            if e1 > 0.0:
                res["lap1_vi_ok"] = True
                res["first_s"] = float(t1[-1] - t1[0])
                res["first_Wh"] = float(e1)

    if code in paired_codes:
        res["audit_reason"] = "paired_in_wh_pairs"
    elif res["qc"] != "verified":
        res["audit_reason"] = "qc_not_verified"
    elif not gps_ok:
        res["audit_reason"] = "gps_invalid"
    elif not t_ok:
        res["audit_reason"] = "time_gap"
    elif not has_vi_valid and vi_valid_frac > 0.0 and len(edges) >= 2:
        res["audit_reason"] = "partial_vi_gap_lap2"
    elif not has_vi_valid:
        res["audit_reason"] = "missing_voltage_or_current"
    elif not soc_ok:
        res["audit_reason"] = "missing_valid_bms_soc"
    elif len(edges) == 1:
        res["audit_reason"] = "no_second_return"
    elif len(edges) == 0:
        res["audit_reason"] = "zero_returns"
    elif not ah_ok:
        res["audit_reason"] = "invalid_ah"
    else:
        res["audit_reason"] = "other"
    return res


def run_extra_audit(x_raw, g_t100s, paired_codes, action_profile):
    raw_map = x_raw.set_index("record_id").to_dict("index")
    items = [
        (str(f), raw_map[f.stem], paired_codes)
        for f in sorted(DETAILS_DIR.glob("*.check"))
        if f.stem in raw_map
    ]
    with ProcessPoolExecutor(max_workers=8) as pool:
        audit_rows = list(pool.map(_audit_one, items, chunksize=8))
    df = pd.DataFrame(audit_rows)

    # Evaluate Lap 1 V*I for extra T100S logs with valid Lap 1 V*I (without polluting wh_pairs.csv).
    extra_eval = df[(df.model == "T100S") & df.lap1_vi_ok & (~df.in_wh_pairs)].copy()
    if len(extra_eval):
        test_sub = x_raw[x_raw.record_id.isin(set(extra_eval.record_id))]
        preds = {}
        for acct, test_grp in test_sub.groupby("account_fe", observed=True):
            p = calibrate(split(g_t100s, acct, test_grp), "T100S", action_profile=action_profile)
            for row in test_grp.itertuples():
                r = dict(
                    x_m=float(row.range_m),
                    y_m=0.0,
                    dz_m=float(row.dh_m),
                    wind_ms=float(row.wind_ms),
                    elev_base_m=float(row.elev_base),
                    slope_far_deg=float(row.slope_far),
                )
                t1, w1 = _predict_first_lap(r, p)
                preds[row.record_id] = (
                    (74.6 + 2.0 * float(row.range_m) / 11.98) * 11.0 / 3.6,
                    t1,
                    w1,
                )
        df["student"] = df["record_id"].map(lambda k: preds[k][0] if k in preds else np.nan)
        df["first_time"] = df["record_id"].map(lambda k: preds[k][1] if k in preds else np.nan)
        df["first_est"] = df["record_id"].map(lambda k: preds[k][2] if k in preds else np.nan)
    else:
        df["student"] = np.nan
        df["first_time"] = np.nan
        df["first_est"] = np.nan

    df = df.sort_values("code").reset_index(drop=True)
    df.to_csv(HERE / "wh_extra_audit.csv", index=False)
    print("extra_audit total:", len(df), "reasons:", df["audit_reason"].value_counts().to_dict())
    extra_vi = df[(~df.in_wh_pairs) & (df.has_vi_valid | df.lap1_vi_ok)]
    if len(extra_vi):
        print("extra_vi logs (not in 13 paired):", len(extra_vi))
        print(extra_vi[["code", "model", "qc", "return_count", "vi_valid_frac", "first_s", "first_Wh", "first_est", "audit_reason"]].to_string(index=False))
    return df


if __name__ == "__main__":
    action_profile = _load_action_profile("T100S")
    v = pd.read_csv(HERE.parent / "v43" / "bamboo_detail.csv")
    valid = v[v.status.eq("paired")].copy()
    keys = set(valid.code)
    mapping = {}
    for f in DETAILS_DIR.glob("*.check"):
        c = "N" + json.loads(f.read_text())["sha_playback"][:14]
        if c in keys:
            mapping[f.stem] = c
    x = source(False)
    z = x[x.record_id.isin(mapping)].copy()
    z["code"] = z.record_id.map(mapping)
    assert set(z.code) == keys and z.code.is_unique and set(z.model) == {"T100S"}
    g = source()
    g = g[g.model.eq("T100S")]
    rows = []
    for acct, test in z.groupby("account_fe", observed=True):
        p = calibrate(split(g, acct, test), "T100S", action_profile=action_profile)
        for a in test.itertuples():
            r = dict(
                x_m=float(a.range_m),
                y_m=0.0,
                dz_m=float(a.dh_m),
                wind_ms=float(a.wind_ms),
                elev_base_m=float(a.elev_base),
                slope_far_deg=float(a.slope_far),
            )
            base = (74.6 + 2.0 * a.range_m / 11.98) * 11.0 / 3.6
            pred = predict(r, p)
            rows.append(dict(
                code=a.code,
                student=base,
                first_est=pred[0][1],
                second_est=pred[1][1],
                first_time=pred[0][0],
                second_time=pred[1][0],
            ))
    d = pd.DataFrame(rows).merge(valid, on="code", validate="one_to_one")
    d = d[[
        "code", "student", "first_est", "second_est", "first_time", "second_time",
        "first_Wh", "second_Wh", "first_s", "second_s", "Ah_gap_pct",
        "return_count", "laps", "load_side_proxy",
    ]]
    d.to_csv(HERE / "wh_pairs.csv", index=False)
    print(
        "matched", len(d),
        "accounts", z.account_fe.nunique(),
        "sites", z.site_id.nunique(),
        "count matched", sum(d.return_count == d.laps),
        "Ah gap", d.Ah_gap_pct.median(),
    )
    print(d.load_side_proxy.value_counts())
    for k in ["first", "second"]:
        for estimator in [k + "_est", "student"] + (["first_Wh"] if k == "second" else []):
            y = d[k + "_Wh"]
            pred_v = d[estimator]
            print(
                k, estimator,
                "Wh MdAPE", round(100 * (pred_v / y - 1).abs().median(), 2),
                "MAE", round((pred_v - y).abs().mean(), 2),
                "bias", round(100 * (pred_v.sum() / y.sum() - 1), 2),
            )
        print(k, "time", round(100 * (d[k + "_time"] / d[k + "_s"] - 1).abs().median(), 2))
    run_extra_audit(x, g, keys, action_profile)
