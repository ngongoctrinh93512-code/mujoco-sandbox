"""Run on node 16. Inputs are V2 retrospective tasks. Keep all model fitting inside folds."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import copy
import csv
import hashlib
import json
import math
from contextlib import ExitStack
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from calibrate import calibrate
from dataset import source
from simulate import export, plan, sample

BASE_DIR = Path(__file__).resolve().parent
DEM_DIR = Path("/data/bamboo_econ_20261103/dem")
POST_HOC_COLS = [
    "platform_laps",
    "net_payload_per_lap_kg",
    "flight_s",
    "battery_start_pct",
    "battery_end_pct",
    "battery_used_pct",
    "soc",
]


def token(t):
    return hashlib.sha256(("day44|" + str(t)).encode()).hexdigest()[:12]


def dump(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def geometry(g, terrain=False):
    h = g[["base_lon", "base_lat", "far_lon", "far_lat", "range_m", "dh_m", "wind_ms"]].median()
    x = (h.far_lon - h.base_lon) * 111319 * math.cos(math.radians(h.base_lat))
    y = (h.far_lat - h.base_lat) * 110900
    angle = math.atan2(y, x)
    r = dict(
        x_m=h.range_m * math.cos(angle),
        y_m=h.range_m * math.sin(angle),
        dz_m=h.dh_m,
        wind_ms=h.wind_ms,
        elev_base_m=float(g["elev_base"].median()),
        slope_far_deg=float(g["slope_far"].median()),
    )
    r = {k: float(v) for k, v in r.items()}
    assert math.isfinite(r["elev_base_m"]) and math.isfinite(r["slope_far_deg"])
    if terrain:
        import rasterio

        points = np.linspace([h.base_lon, h.base_lat], [h.far_lon, h.far_lat], 41)
        v = []
        with ExitStack() as stack:
            tiles = [stack.enter_context(rasterio.open(fn)) for fn in sorted(DEM_DIR.glob("Cop30*.tif"))]
            for lon, lat in points:
                src = next(
                    src
                    for src in tiles
                    if src.bounds.left <= lon < src.bounds.right and src.bounds.bottom < lat <= src.bounds.top
                )
                v.append(float(next(src.sample([(lon, lat)]))[0]))
            v = np.array(v)
            assert np.isfinite(v).all() and v.min() > 0
            r["terrain_m"] = (v - v[0]).round(3).tolist()
    return r


def task(d, code, terrain=False):
    return dict(
        model=str(d.model.iloc[0]),
        target_kg=round(float(d.net_payload_kg.sum()), 3),
        routes=[geometry(g, terrain) for _, g in d.groupby("site_id", observed=True)],
        seed=int(code, 16),
        draws=99,
    )


def baseline(cfg, n_by_site=None):
    out = dict(laps=0, sorties=0, s=0.0, pp=0.0)
    for i, r in enumerate(cfg["routes"]):
        seconds = 74.6 + 2 * math.hypot(r["x_m"], r["y_m"]) / 11.98
        pp = seconds * 11000 / 3600 / 21.32
        n = n_by_site[i] if n_by_site else math.ceil(cfg["target_kg"] / len(cfg["routes"]) / 70.4)
        out["laps"] += n
        out["sorties"] += math.ceil(n / max(1, math.floor(90 / pp)))
        out["s"] += seconds * n
        out["pp"] += pp * n
    return out


def fixed70_params(p):
    """Ablation parameter set: fixed 70 kg per lap without any post-hoc test leakage."""
    p70 = copy.deepcopy(p)
    w = dict(p70["weights"])
    w["mean_kg"] = 70.0
    for k in ("acct_sd_kg", "day_sd_kg", "sortie_sd_kg"):
        if k in w:
            w[k] = 0.0
    p70["weights"] = w
    unc = p70.get("uncertainty")
    if isinstance(unc, dict):
        for k in ("acct_effects", "day_resids"):
            if k in unc and unc[k]:
                unc[k] = [[float(e[0]), float(e[1]), 0.0] for e in unc[k]]
    return p70


def load_v44_lookup(path=None):
    if path is None:
        path = BASE_DIR.parent / "dayplan" / "daily.csv"
    path = Path(path)
    if not path.exists():
        return {}
    out = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            laps_v = float(row["pred_laps"])
            sorties_v = float(row["pred_sorties"])
            out[row["code"]] = dict(
                v44_laps=int(laps_v) if laps_v.is_integer() else laps_v,
                v44_sorties=int(sorties_v) if sorties_v.is_integer() else sorties_v,
                v44_s=float(row["pred_s"]),
                v44_pp=float(row["pred_pp"]),
            )
    return out


def observations(d):
    return dict(
        obs_laps=int(d.platform_laps.sum()),
        obs_sorties=len(d),
        obs_s=float(d.flight_s.sum()),
        obs_pp=float(d.battery_used_pct.sum()) if d.soc.all() else None,
        obs_45=int(d.platform_laps.isin([4, 5]).sum()),
    )


def evaluate(pair):
    if len(pair) == 3:
        cfg, p, v44 = pair
    else:
        cfg, p = pair
        v44 = None
    a, rows = sample(cfg, p)
    f70, _ = sample(cfg, fixed70_params(p))
    b = baseline(cfg)
    c = baseline(cfg, [sum(z["site"] == j + 1 for z in rows) for j in range(len(cfg["routes"]))])
    hist = {}
    for z in rows:
        hist[z["sortie"]] = hist.get(z["sortie"], 0) + 1
    result = dict(
        pred_45=sum(v in (4, 5) for v in hist.values()),
        over_budget=a["over_budget"],
        shared_s=c["s"],
        shared_pp=c["pp"],
    )
    for k in ["laps", "sorties", "s", "pp"]:
        result.update(
            {
                "pred_" + k: a[k],
                "student_" + k: b[k],
                "fixed70_" + k: f70[k],
                "lo_" + k: a["lo_" + k],
                "hi_" + k: a["hi_" + k],
            }
        )
        if v44 is not None and ("v44_" + k) in v44:
            result["v44_" + k] = v44["v44_" + k]
    result["pred_kg"] = a["kg"]
    return result, a, rows


def split(g, acct, test):
    train = g[g.account_fe.ne(acct)]
    for k in ["site_id", "aircraft_fe", "pilot_fe"]:
        train = train[~train[k].isin(test[k])]
    for k in ["account_fe", "aircraft_fe", "site_id", "pilot_fe", "record_id"]:
        assert not set(train[k]) & set(test[k])
    return train


def worked_example(raw, x):
    closed_path = BASE_DIR.parent.parent / "fleet" / "closed_results.csv"
    ids = set(pd.read_csv(closed_path).query('group=="day"').record_id)
    d = raw[raw.record_id.isin(ids)]
    assert len(d) == 32 and d.day.nunique() == 1
    all_day = raw[raw.day.isin(d.day)]
    print(
        "Example omissions",
        all_day[~all_day.record_id.isin(ids)][
            ["platform_laps", "net_payload_kg", "flight_s", "battery_used_pct"]
        ].to_dict("records"),
        flush=True,
    )
    m = str(d.model.iloc[0])
    p = calibrate(split(x[x.model.eq(m)], d.account_fe.iloc[0], all_day), m)
    c = task(d, token("pingshan"), True)
    for f, obj in [("example.json", c), ("example_fit.json", {m: p})]:
        Path(f).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    a, rows = sample(c, p)
    a.update(observations(d))
    v44_ex = BASE_DIR.parent / "dayplan" / "example" / "summary.json"
    if v44_ex.exists():
        v44_s = json.loads(v44_ex.read_text(encoding="utf-8"))
        for k in ("laps", "sorties", "s", "pp", "wh"):
            if k in v44_s:
                a["v44_" + k] = v44_s[k]
    export(c, a, rows, "example", params=p)
    print("Example", a, flush=True)


def main():
    raw = source(False)
    x = source()
    print("Raw and eligible", len(raw), raw.day.nunique(), len(x), x.day.nunique(), flush=True)
    worked_example(raw, x)
    assert len(x) == 46676 and x.day.nunique() == 1513

    # Full-training fit saved strictly for custom downstream tasks (NEVER used in holdout evaluation).
    params_v45 = {str(m): calibrate(g, str(m)) for m, g in x.groupby("model", observed=True)}
    Path("params_v45.json").write_text(json.dumps(params_v45, indent=2, allow_nan=False), encoding="utf-8")

    v44_map = load_v44_lookup(BASE_DIR.parent / "dayplan" / "daily.csv")

    groups = []
    work = []
    meta = []
    folds = []
    fold_params = {}
    for m, g in x.groupby("model", observed=True):
        m = str(m)
        fold_params[m] = {}
        for acct, test in g.groupby("account_fe", observed=True):
            train = split(g, acct, test)
            p = calibrate(train, m)
            anon = token("A" + str(acct))
            fold_params[m][anon] = p
            folds.append(
                dict(
                    model=m,
                    account=anon,
                    train_days=train.day.nunique(),
                    train_records=len(train),
                    energy_fit=p["energy_records"],
                    test_days=test.day.nunique(),
                    test_records=len(test),
                    overlap=0,
                )
            )
            for i, d in test.groupby("day"):
                code = token(i)
                cfg = task(d, code)
                if len(work) % 30 == 0:
                    masked = d.copy()
                    for k in POST_HOC_COLS:
                        masked[k] = None
                    assert task(masked, code) == cfg
                work.append((cfg, p, v44_map[code]) if code in v44_map else (cfg, p))
                meta.append(
                    dict(
                        code=code,
                        model=m,
                        account=anon,
                        site_count=len(cfg["routes"]),
                        target_kg=cfg["target_kg"],
                        **observations(d),
                    )
                )
    if v44_map and not all(len(w) == 3 for w in work):
        work = [(w[0], w[1]) for w in work]
    dump(Path("folds.csv"), folds)
    Path("fold_params.json").write_text(json.dumps(fold_params, allow_nan=False), encoding="utf-8")
    print("Fitted", len(folds), len(work), flush=True)
    Path("plans").mkdir(exist_ok=True)
    with Pool(16) as pool:
        for md, pair, (res, a, rows) in zip(meta, work, pool.imap(evaluate, work, chunksize=6)):
            groups.append(dict(md, **res))
            Path("plans", md["code"] + ".json").write_text(
                json.dumps([pair[0], a, rows], separators=(",", ":"), allow_nan=False),
                encoding="utf-8",
            )
    dump(Path("daily.csv"), groups)
    print("Done", len(groups), flush=True)


if __name__ == "__main__":
    main()
