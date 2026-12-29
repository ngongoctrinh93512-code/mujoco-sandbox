"""Extract empirical UAV action profiles from verified V2-matched DJI telemetry logs.

Fitting/offline diagnostic script (runs with numpy/pandas/rasterio on gpu016).
Outputs anonymized per-lap phase metrics (`log_phases_281.parquet`) and
per-model defaults (`action_profile_defaults.json`). Zero raw GPS coordinates or
real account/record IDs are written to output deliverables.
"""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STD_DIR = ROOT / "std"
DETAILS_DIR = Path("/data/zh_dji_session41/pilot/details")
V2_PARQUET_DIR = Path("/data/bamboo_mujoco_sim/inputs/zhushan_v2")
DEM_VRT = Path("/data/nanping_tea_v2_20261206/dem/nanping_cop30.vrt")

sys.path.insert(0, str(STD_DIR))
from extract import sub, val  # noqa: E402
from wire import parse  # noqa: E402

ACTION_KEYS = (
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
    "d_cruise_scale",
)

FALLBACK_DEFAULTS = {
    "T100": {
        "arming_s": 8.5,
        "v_cruise_max": 13.1,
        "v_cruise_accel": 2.0,
        "v_up_max": 4.0,
        "v_dn_max": 4.0,
        "h_out_margin_m": 31.0,
        "h_in_margin_m": 38.0,
        "h_pick_margin_m": 10.0,
        "hook_first_s": 25.0,
        "hook_repeat_s": 19.0,
        "release_s": 10.0,
        "land_s": 12.0,
        "d_cruise_scale": 1.03,
    },
    "T100S": {
        "arming_s": 8.1,
        "v_cruise_max": 13.7,
        "v_cruise_accel": 2.15,
        "v_up_max": 4.0,
        "v_dn_max": 4.0,
        "h_out_margin_m": 38.0,
        "h_in_margin_m": 46.0,
        "h_pick_margin_m": 15.0,
        "hook_first_s": 28.0,
        "hook_repeat_s": 22.0,
        "release_s": 12.0,
        "land_s": 14.0,
        "d_cruise_scale": 1.03,
    },
}

_DEM_DS = None


def anon_hash(val_str: str, prefix: str = "P", nhex: int = 14) -> str:
    digest = hashlib.sha256(("v45-ap-anon|" + str(val_str)).encode("utf-8")).hexdigest()
    return f"{prefix}{digest[:nhex]}"


def _upper_envelope(vals: np.ndarray) -> np.ndarray:
    pts = [(i, float(v)) for i, v in enumerate(vals)]
    hull = []
    for p in pts:
        while len(hull) >= 2:
            x1, y1 = hull[-2]
            x2, y2 = hull[-1]
            x3, y3 = p
            if (y2 - y1) * (x3 - x1) <= (y3 - y1) * (x2 - x1):
                hull.pop()
            else:
                break
        hull.append(p)
    xs = np.array([p[0] for p in hull], dtype=float)
    ys = np.array([p[1] for p in hull], dtype=float)
    return np.interp(np.arange(len(vals), dtype=float), xs, ys)


def _get_dem():
    global _DEM_DS
    if _DEM_DS is False:
        return None
    if _DEM_DS is None:
        if not DEM_VRT.exists():
            _DEM_DS = False
            return None
        import rasterio

        _DEM_DS = rasterio.open(DEM_VRT)
    return _DEM_DS


def _sample_dem(lons: np.ndarray, lats: np.ndarray):
    ds = _get_dem()
    if ds is None:
        return None
    b = ds.bounds
    if not (
        b.left <= float(lons.min())
        and float(lons.max()) <= b.right
        and b.bottom <= float(lats.min())
        and float(lats.max()) <= b.top
    ):
        return None
    from rasterio.windows import Window
    from scipy.ndimage import map_coordinates

    u, v = (~ds.transform) * (lons, lats)
    u = np.asarray(u, dtype=float) - 0.5
    v = np.asarray(v, dtype=float) - 0.5
    left = int(np.floor(u.min())) - 2
    top = int(np.floor(v.min())) - 2
    width = int(np.ceil(u.max())) - left + 4
    height = int(np.ceil(v.max())) - top + 4
    if left < 0 or top < 0 or left + width > ds.width or top + height > ds.height:
        return None
    dem = ds.read(1, window=Window(left, top, width, height), masked=True).astype(float)
    if np.ma.getmaskarray(dem).any() or not np.isfinite(dem).all():
        return None
    return map_coordinates(np.asarray(dem), [v - top, u - left], order=1, mode="nearest")


def load_verified_manifest() -> pd.DataFrame:
    pq = next(V2_PARQUET_DIR.glob("02*parquet"))
    cols = [
        "record_id",
        "model",
        "site_id",
        "sample_bamboo_main",
        "range_m",
        "dh_m",
        "elev_base",
        "elev_far",
        "slope_far",
        "wind_ms",
        "base_lon",
        "base_lat",
        "far_lon",
        "far_lat",
        "flight_s",
    ]
    v2 = pd.read_parquet(pq, columns=cols)
    v2 = v2[v2.sample_bamboo_main.eq(1) & v2.model.isin(["T100", "T100S"])].copy()

    checks = []
    for cp in sorted(DETAILS_DIR.glob("*.check")):
        chk = json.loads(cp.read_text())
        if chk.get("qc") != "verified":
            continue
        jp = cp.with_suffix(".json")
        if not jp.exists():
            continue
        meta = json.loads(jp.read_text())
        sn = meta.get("serial_number", cp.stem)
        checks.append(
            dict(
                record_id=sn,
                stem=cp.stem,
                offset=int(chk["offset"]),
                chk_gap=float(chk.get("gap", np.nan)),
                delivery_work_lap=int(meta.get("delivery_work_lap") or 0),
                delivery_net_weight_g=float(meta.get("delivery_net_weight") or 0.0),
                is_weight=bool(meta.get("is_weight", False)),
            )
        )
    cdf = pd.DataFrame(checks)
    merged = v2.merge(cdf, on="record_id", how="inner", validate="one_to_one")
    return merged.sort_values("record_id").reset_index(drop=True)


def extract_telemetry_record(row_d: dict):
    """Parse one .bin/.std pair and return (arr, status) where arr columns are
    [t_s, x_m, y_m, h_rel_m, vxy_ms, vz_ms, down_m, load_kg, lon, lat]."""
    stem = row_d["stem"]
    off = int(row_d["offset"])
    bin_path = DETAILS_DIR / f"{stem}.bin"
    std_path = DETAILS_DIR / f"{stem}.std"
    if not bin_path.exists() or not std_path.exists():
        return None, "missing_file"

    frames = parse(bin_path.read_bytes())[2]
    std_all = parse(std_path.read_bytes())[1]
    if len(frames) < 10 or off + len(frames) > len(std_all):
        return None, "length_mismatch"
    std_recs = std_all[off : off + len(frames)]

    recs = []
    for f_bytes, s_bytes in zip(frames, std_recs):
        fa = parse(f_bytes)
        sa = parse(s_bytes)
        b2 = sub(fa, 2)
        p1 = sub(sa, 1)
        vel = sub(p1, 26)
        lon = val(b2, 1, np.nan)
        lat = val(b2, 2, np.nan)
        t_raw = val(p1, 28, 0)
        h_rel = val(p1, 5, 0)
        vxy = math.hypot(val(vel, 1, 0), val(vel, 2, 0))
        vup = -val(vel, 3, 0)
        down_m = np.nan
        load_kg = np.nan
        for v in sub(sa, 20).get(1, []):
            mm = parse(v)
            kind = (val(mm, 1, 0), val(mm, 2, 0))
            if kind == (5, 6):
                down_m = val(sub(mm, 4), 2, 0) / 10.0
            elif kind == (8, 9):
                load_kg = val(sub(mm, 4), 1, 0) / 100.0
        recs.append((t_raw, lon, lat, h_rel, vxy, vup, down_m, load_kg))

    arr = np.array(recs, dtype=float)
    if not np.isfinite(arr[:, :3]).all() or (arr[:, 1:3] == 0.0).any():
        return None, "missing_coords"
    keep = np.r_[True, np.diff(arr[:, 0]) > 0.0]
    arr = arr[keep]
    if len(arr) < 10:
        return None, "too_short"
    t = arr[:, 0] - arr[0, 0]
    dt = np.diff(t)
    if len(dt) == 0 or float(dt.max()) > 1.0:
        return None, "max_dt_gt_1s"

    scale = np.array(
        [111319.0 * math.cos(math.radians(float(row_d["base_lat"]))), 110900.0],
        dtype=float,
    )
    origin = np.array([float(row_d["base_lon"]), float(row_d["base_lat"])], dtype=float)
    xy = (arr[:, 1:3] - origin) * scale
    xy -= xy[0]
    out = np.column_stack([t, xy[:, 0], xy[:, 1], arr[:, 3], arr[:, 4], arr[:, 5], arr[:, 6], arr[:, 7], arr[:, 1], arr[:, 2]])
    return out, "ok"


def segment_laps_hysteresis(r: np.ndarray, high_m: float = 45.0, low_m: float = 25.0):
    """Return list of return indices where r crosses >= high_m then <= low_m."""
    ret_idx = []
    armed = False
    for i, dist in enumerate(r):
        if not armed and dist >= high_m:
            armed = True
        if armed and dist <= low_m:
            ret_idx.append(i)
            armed = False
    return ret_idx


def _extract_record_phases(row_d: dict):
    arr, status = extract_telemetry_record(row_d)
    if arr is None:
        return dict(status=status, laps=[])

    t = arr[:, 0]
    xy = arr[:, 1:3]
    h = arr[:, 3]
    vxy = arr[:, 4]
    vz = arr[:, 5]
    down = arr[:, 6]
    load = arr[:, 7]
    lons = arr[:, 8]
    lats = arr[:, 9]

    r = np.linalg.norm(xy, axis=1)
    ret_idx = segment_laps_hysteresis(r, 45.0, 25.0)
    if not ret_idx:
        return dict(status="no_laps", laps=[])

    g_raw = _sample_dem(lons, lats)
    if g_raw is not None:
        gnd = g_raw - g_raw[0]
        in_dem = True
    else:
        gnd = np.clip(r / max(float(row_d["range_m"]), 1.0), 0.0, 1.0) * float(row_d["dh_m"])
        in_dem = False

    turn_a = [0]
    for k in range(len(ret_idx) - 1):
        i0 = ret_idx[k]
        dep = np.flatnonzero(r[i0:] > 25.0)
        i1 = i0 + int(dep[0]) if len(dep) else ret_idx[k + 1]
        min_h_i = i0 + int(np.argmin(h[i0 : i1 + 1]))
        j = min_h_i
        while j < i1 and vxy[j] < 1.8 and abs(vz[j]) < 1.2:
            j += 1
        turn_a.append(j)

    liftoff = np.flatnonzero((h > 2.0) | (vxy > 1.5))
    arm_s = float(t[liftoff[0]]) if len(liftoff) else 0.0

    pk0 = int(np.argmax(r[: ret_idx[0] + 1]))
    w0 = load[: ret_idx[0] + 1]
    valw = (w0 >= 20.0) & (w0 < 200.0)
    a_w, b_w = int(valw[: pk0 + 1].sum()), int(valw[pk0:].sum())
    if a_w + b_w >= 20:
        load_side = "outbound" if a_w > 2 * b_w else ("inbound" if b_w > 2 * a_w else "mixed")
    else:
        load_side = "unknown"

    is_delivery = bool(
        row_d["delivery_work_lap"] > 0
        and row_d["is_weight"]
        and row_d["delivery_net_weight_g"] > 0.0
    )
    anon_rec = anon_hash(row_d["record_id"], "R", 14)
    anon_site = anon_hash(row_d["site_id"], "S", 12)
    range_m = float(row_d["range_m"])
    dh_m = float(row_d["dh_m"])
    dsm_max_m = float(gnd[: ret_idx[-1] + 1].max())
    crest_m = max(0.0, dh_m, dsm_max_m)

    lap_rows = []
    for li, ri in enumerate(ret_idx):
        s0 = turn_a[li]
        e0 = turn_a[li + 1] if li < len(ret_idx) - 1 else len(t) - 1
        pk = s0 + int(np.argmax(r[s0 : ri + 1]))
        rmax = float(r[pk])
        if rmax < 45.0:
            continue

        s_norm = np.linspace(0.0, 1.0, 21)
        so = np.clip(r[s0 : pk + 1] / max(rmax, 1.0), 0.0, 1.0)
        g_line = np.array(
            [
                float(np.median(gnd[s0 : pk + 1][np.abs(so - sg) <= 0.08]))
                if (np.abs(so - sg) <= 0.08).any()
                else sg * dh_m
                for sg in s_norm
            ],
            dtype=float,
        )
        env_line = _upper_envelope(g_line)
        env_at_pts = np.interp(r[s0 : ri + 1] / max(rmax, 1.0), s_norm, env_line)

        db = np.linalg.norm(xy[s0 : ri + 1] - xy[pk], axis=1)
        near_b = np.flatnonzero((db <= 25.0) & (r[s0 : ri + 1] >= max(rmax - 25.0, 0.80 * rmax)))
        if len(near_b) == 0:
            near_b = np.array([pk - s0])
        b_enter = s0 + int(near_b[0])
        b_exit = s0 + int(near_b[-1])
        b_sub = np.arange(b_enter, b_exit + 1)

        # Hook dwell near B: total stationary seconds near B
        dt_b = np.diff(t[b_enter : b_exit + 1])
        if len(dt_b):
            hk_mask = (vxy[b_enter:b_exit] < 2.2) & (np.abs(vz[b_enter:b_exit]) < 1.2)
            hook_s = float(np.sum(dt_b[hk_mask]))
        else:
            hook_s = 0.0

        dep_start = int(liftoff[0]) if (li == 0 and len(liftoff)) else s0
        mv = np.flatnonzero((r[dep_start : pk + 1] >= 25.0) | (vxy[dep_start : pk + 1] >= 4.0))
        dep_end = dep_start + int(mv[0]) if len(mv) else dep_start
        climb_a_s = float(t[dep_end] - t[dep_start]) if dep_end >= dep_start else 0.0

        out_c = np.arange(dep_end, b_enter + 1)
        out_c = out_c[vxy[out_c] >= 3.0]
        in_c = np.arange(b_exit, ri + 1)
        in_c = in_c[vxy[in_c] >= 3.0]

        dt_lap = np.diff(t[s0 : ri + 1])
        dv_lap = np.diff(vxy[s0 : ri + 1]) / np.maximum(dt_lap, 1e-3)
        acc_pts = dv_lap[(vxy[s0:ri] >= 1.5) & (dv_lap > 0.5)]

        rel_s = np.nan
        land_s = np.nan
        if li < len(ret_idx) - 1:
            dt_rel = np.diff(t[ri : e0 + 1])
            if len(dt_rel):
                rel_mask = (vxy[ri:e0] < 2.0) & (np.abs(vz[ri:e0]) < 1.2)
                rel_s = float(np.sum(dt_rel[rel_mask]))
            else:
                rel_s = 0.0
        else:
            # Final landing phase: after release/below 15 m until touchdown (h <= 0.5 m or end)
            tail = np.arange(ri, len(t))
            low_tail = tail[h[tail] <= 15.0]
            if len(low_tail) >= 2:
                land_s = float(t[-1] - t[low_tail[0]])
                land_s = min(land_s, 22.0)

        env_out = env_at_pts[out_c - s0] if len(out_c) else np.array([0.0])
        env_in = env_at_pts[in_c - s0] if len(in_c) else np.array([0.0])
        path_xy = float(np.sum(np.linalg.norm(np.diff(xy[s0 : ri + 1], axis=0), axis=1)))
        full_path = float(r[s0]) + path_xy + float(r[ri])
        d_scale = full_path / max(2.0 * rmax, 1.0)

        gnd_b = float(gnd[pk])
        down_b = down[b_sub]
        down_pick = float(np.nanmin(down_b)) if np.isfinite(down_b).any() else np.nan
        pick_agl = float(h[b_sub].min() - gnd_b)
        pick_margin = down_pick if (np.isfinite(down_pick) and down_pick > 1.0) else max(8.0, pick_agl)

        lap_rows.append(
            dict(
                record_id=anon_rec,
                site_id=anon_site,
                model=str(row_d["model"]),
                lap=li + 1,
                is_first=(li == 0),
                is_last=(li == len(ret_idx) - 1),
                is_delivery=is_delivery,
                load_side=load_side,
                in_dem=in_dem,
                range_m=range_m,
                dh_m=dh_m,
                dsm_max_m=dsm_max_m,
                crest_m=crest_m,
                r_max_m=rmax,
                ret_s=float(t[ri] - t[s0]),
                lap_total_s=float(t[e0] - t[s0]),
                arming_s=arm_s if li == 0 else np.nan,
                climb_a_s=climb_a_s,
                v_out_med=float(np.median(vxy[out_c])) if len(out_c) else np.nan,
                v_in_med=float(np.median(vxy[in_c])) if len(in_c) else np.nan,
                v_cruise_p95=float(np.percentile(vxy[s0 : ri + 1], 95)),
                v_cruise_accel=float(np.percentile(acc_pts, 75)) if len(acc_pts) else np.nan,
                v_up_p95=float(np.percentile(vz[s0 : ri + 1][vz[s0 : ri + 1] > 0.5], 95))
                if (vz[s0 : ri + 1] > 0.5).any()
                else np.nan,
                v_dn_p95=float(np.percentile(-vz[s0 : ri + 1][vz[s0 : ri + 1] < -0.5], 95))
                if (vz[s0 : ri + 1] < -0.5).any()
                else np.nan,
                h_out_med=float(np.median(h[out_c])) if len(out_c) else np.nan,
                h_in_med=float(np.median(h[in_c])) if len(in_c) else np.nan,
                h_out_crest_margin_m=float(h[s0 : pk + 1].max() - crest_m),
                h_in_crest_margin_m=float(h[pk : ri + 1].max() - crest_m),
                h_out_env_margin_m=float(np.median(h[out_c] - env_out)) if len(out_c) else np.nan,
                h_in_env_margin_m=float(np.median(h[in_c] - env_in)) if len(in_c) else np.nan,
                h_pick_margin_m=float(pick_margin),
                hook_s=hook_s,
                release_s=rel_s,
                land_s=land_s,
                d_cruise_scale=float(np.clip(d_scale, 1.0, 1.35)),
            )
        )
    return dict(status="ok", laps=lap_rows)


def fit_action_profile(df_phases: pd.DataFrame, model: str) -> dict:
    """Fit action_profile dict for `model` using site-equal medians (no site dominance)."""
    fb = dict(FALLBACK_DEFAULTS.get(model, FALLBACK_DEFAULTS["T100"]))
    g = df_phases[df_phases["model"] == model].copy()
    if g.empty:
        return fb
    if "is_delivery" in g.columns and g["is_delivery"].any():
        g = g[g["is_delivery"]].copy()

    g_first = g[g["is_first"]]

    def site_med(sub_df: pd.DataFrame, col: str, default: float, lo: float, hi: float) -> float:
        if sub_df.empty or col not in sub_df.columns:
            return float(default)
        s = sub_df.groupby("site_id", observed=True)[col].median().dropna()
        if len(s) == 0:
            return float(default)
        return float(np.clip(float(s.median()), lo, hi))

    arming_s = site_med(g_first, "arming_s", fb["arming_s"], 3.0, 15.0)
    v_cruise_max = site_med(g, "v_cruise_p95", fb["v_cruise_max"], 8.0, 18.0)
    v_cruise_accel = site_med(g, "v_cruise_accel", fb["v_cruise_accel"], 1.0, 4.0)
    v_up_max = site_med(g, "v_up_p95", fb["v_up_max"], 2.5, 6.0)
    v_dn_max = site_med(g, "v_dn_p95", fb["v_dn_max"], 2.5, 6.0)

    g_dem = g[g["in_dem"]] if ("in_dem" in g.columns and g["in_dem"].any()) else g
    h_out_margin_m = site_med(g_dem, "h_out_env_margin_m", fb["h_out_margin_m"], 18.0, 50.0)
    h_in_margin_m = site_med(g_dem, "h_in_env_margin_m", fb["h_in_margin_m"], max(h_out_margin_m + 3.0, 24.0), 60.0)
    h_pick_margin_m = site_med(g_dem, "h_pick_margin_m", fb["h_pick_margin_m"], 8.0, 30.0)

    # Use valid hook_s (> 2.0s) across delivery flights; keep inbound-loaded sites when >= 4 sites exist
    g_hk = g[g["hook_s"] >= 2.0] if (g["hook_s"] >= 2.0).any() else g
    g_hk_in = g_hk[g_hk["load_side"].isin(["inbound", "mixed", "unknown"])] if "load_side" in g_hk.columns else g_hk
    if g_hk_in["site_id"].nunique() >= 4:
        g_hk = g_hk_in
    hook_first_s = site_med(g_hk[g_hk["is_first"]], "hook_s", fb["hook_first_s"], 10.0, 40.0)
    hook_repeat_s = site_med(g_hk[~g_hk["is_first"]], "hook_s", fb["hook_repeat_s"], 8.0, 35.0)
    g_rel = g[g["release_s"] >= 2.0] if (g["release_s"] >= 2.0).any() else g
    release_s = site_med(g_rel, "release_s", fb["release_s"], 6.0, 25.0)
    land_s = site_med(g[g["is_last"]], "land_s", fb["land_s"], 6.0, 22.0)
    d_cruise_scale = site_med(g, "d_cruise_scale", fb["d_cruise_scale"], 1.0, 1.15)

    return dict(
        arming_s=round(arming_s, 3),
        v_cruise_max=round(v_cruise_max, 3),
        v_cruise_accel=round(v_cruise_accel, 3),
        v_up_max=round(v_up_max, 3),
        v_dn_max=round(v_dn_max, 3),
        h_out_margin_m=round(h_out_margin_m, 3),
        h_in_margin_m=round(h_in_margin_m, 3),
        h_pick_margin_m=round(h_pick_margin_m, 3),
        hook_first_s=round(hook_first_s, 3),
        hook_repeat_s=round(hook_repeat_s, 3),
        release_s=round(release_s, 3),
        land_s=round(land_s, 3),
        d_cruise_scale=round(d_cruise_scale, 4),
    )


def build_all():
    manifest = load_verified_manifest()
    records = manifest[
        [
            "record_id",
            "site_id",
            "model",
            "stem",
            "offset",
            "range_m",
            "dh_m",
            "base_lon",
            "base_lat",
            "delivery_work_lap",
            "delivery_net_weight_g",
            "is_weight",
        ]
    ].to_dict("records")

    statuses = {}
    laps = []
    with ProcessPoolExecutor(max_workers=16) as pool:
        for res in pool.map(_extract_record_phases, records, chunksize=8):
            st = res["status"]
            statuses[st] = statuses.get(st, 0) + 1
            laps.extend(res["laps"])

    n_total = len(records)
    n_parse_ok = statuses.get("ok", 0) + statuses.get("no_laps", 0)
    fail_rate = 1.0 - n_parse_ok / max(n_total, 1)
    print(f"Manifest records={n_total}, statuses={statuses}, parse_fail_rate={100.0 * fail_rate:.2f}%", flush=True)
    if fail_rate > 0.10:
        raise RuntimeError(f"Parse failure rate too high: {100.0 * fail_rate:.2f}% > 10%")

    df_phases = pd.DataFrame(laps)
    assert not any(k in df_phases.columns for k in ("lon", "lat", "base_lon", "base_lat", "far_lon", "far_lat"))
    assert set(df_phases["record_id"]).isdisjoint(set(manifest["record_id"]))
    assert set(df_phases["site_id"]).isdisjoint(set(manifest["site_id"]))

    df_phases.to_parquet(HERE / "log_phases_281.parquet", index=False)
    defaults = {m: fit_action_profile(df_phases, m) for m in ("T100", "T100S")}
    (HERE / "action_profile_defaults.json").write_text(
        json.dumps(defaults, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("Saved log_phases_281.parquet (rows=", len(df_phases), ", recs=", df_phases.record_id.nunique(), ")", flush=True)
    print("action_profile_defaults.json:\n" + json.dumps(defaults, indent=2), flush=True)


if __name__ == "__main__":
    build_all()
