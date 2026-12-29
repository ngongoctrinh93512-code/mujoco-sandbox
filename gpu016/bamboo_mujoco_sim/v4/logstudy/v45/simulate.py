"""V4.5 conditional day simulation. Pure Python standard library only. All heights relative to A."""
import argparse
import csv
import gzip
import json
import math
import random
from itertools import groupby
from pathlib import Path

import battery
from trajectory import trace
from weights import draw_weights

CFG_ALLOWED = frozenset({
    "model",
    "target_kg",
    "routes",
    "start_pct",
    "reserve_pct",
    "swap_s",
    "capacity_wh",
    "seed",
    "draws",
    "use_stochastic_battery",
})
ROUTE_ALLOWED = frozenset({
    "x_m",
    "y_m",
    "dz_m",
    "wind_ms",
    "elev_base_m",
    "slope_far_deg",
    "terrain_m",
    "corridor_m",
    "z_out_m",
    "z_in_m",
    "hook_s_override",
    "clearance_m",
    "sling_m",
    "lateral_sd_m",
})
FORBIDDEN_KEYS = frozenset({
    "margin_above_reserve_pp",
    "predicted_remaining_unclipped",
})

DEFAULT_WIND_MS = 1.0
DEFAULT_SLOPE_FAR_DEG = 25.8
DEFAULT_ELEV_BASE_M = 625.0
DEFAULT_TARGET_KG = 8000.0


def _num(val, name):
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Expected finite numeric {name}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite {name}")
    return f


def _validate_profile(vals, name):
    if vals is None:
        return
    if isinstance(vals, (str, bytes)) or not hasattr(vals, "__len__"):
        raise ValueError(f"Invalid profile {name}")
    if len(vals) < 2:
        raise ValueError(f"Expected two or more finite values in {name}")
    for v in vals:
        _num(v, name)


def _scale_bat_params(bat_params, capacity_wh=None):
    bat = dict(bat_params)
    nom_cap = _num(bat["nominal_capacity_wh"], "nominal_capacity_wh")
    if nom_cap <= 0.0:
        raise ValueError("Invalid nominal_capacity_wh")
    if capacity_wh is not None:
        cap = _num(capacity_wh, "capacity_wh")
        if cap <= 0.0:
            raise ValueError("Invalid capacity_wh")
        if abs(cap - nom_cap) > 1e-9:
            ratio = cap / nom_cap
            bat["nominal_capacity_wh"] = cap
            if "wh_per_pp_high" in bat:
                bat["wh_per_pp_high"] = float(bat["wh_per_pp_high"]) * ratio
            if "wh_per_pp_low" in bat:
                bat["wh_per_pp_low"] = float(bat["wh_per_pp_low"]) * ratio
    return bat


def _quantile(ordered, q):
    if not ordered:
        raise ValueError("Empty sample for quantile")
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * q
    lo = math.floor(pos)
    hi = min(math.ceil(pos), len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def features_clock(
    d,
    dz,
    wind,
    kg,
    slope_far=DEFAULT_SLOPE_FAR_DEG,
    elev_base=DEFAULT_ELEV_BASE_M,
    target_kg=DEFAULT_TARGET_KG,
):
    return [
        1.0,
        d / 300.0,
        max(dz, 0.0) / 100.0,
        max(-dz, 0.0) / 100.0,
        wind / 2.0,
        (kg - 70.0) / 30.0,
        slope_far / 30.0,
        (elev_base - 600.0) / 500.0,
        1.0 / (1.0 + target_kg / 3000.0),
    ]


def features_kw(d, dz, wind, kg, elev_base=DEFAULT_ELEV_BASE_M):
    return [
        1.0,
        d / 300.0,
        max(dz, 0.0) / 100.0,
        max(-dz, 0.0) / 100.0,
        wind / 2.0,
        (kg - 70.0) / 30.0,
        (elev_base - 600.0) / 500.0,
    ]


def cost(route, kg, p, target_kg=DEFAULT_TARGET_KG, extra=0.0, scale=(1.0, 1.0)):
    clock_coef = p["clock"]
    kw_coef = p["kw"]
    if len(clock_coef) != 9 or len(kw_coef) != 7:
        raise ValueError("Expected V4.5 clock (9) and kw (7) parameter vectors")
    d = math.hypot(float(route["x_m"]), float(route["y_m"]))
    dz = float(route["dz_m"])
    wind = float(route.get("wind_ms", DEFAULT_WIND_MS))
    slope_far = float(route.get("slope_far_deg", DEFAULT_SLOPE_FAR_DEG))
    elev_base = float(route.get("elev_base_m", DEFAULT_ELEV_BASE_M))
    t_kg = float(target_kg)
    w_kg = float(kg)
    xc = features_clock(d, dz, wind, w_kg, slope_far, elev_base, t_kg)
    xk = features_kw(d, dz, wind, w_kg, elev_base)
    clock = max(25.0, math.fsum(a * b for a, b in zip(xc, clock_coef))) * float(scale[0]) + float(extra)
    kw = max(4.0, math.fsum(a * b for a, b in zip(xk, kw_coef))) * float(scale[1])
    return clock, clock * kw / 3.6


def single(route, kg, p, target_kg=DEFAULT_TARGET_KG):
    return cost(route, kg, p, target_kg=target_kg, extra=float(p["sortie_overhead_s"]))


def _validate_route(r):
    if not isinstance(r, dict):
        raise ValueError("Route must be a dict")
    if set(r) - ROUTE_ALLOWED or (FORBIDDEN_KEYS & set(r)):
        raise ValueError("Unexpected route field")
    if not all(k in r for k in ("x_m", "y_m", "dz_m")):
        raise ValueError("Missing required route geometry field")
    xm = _num(r["x_m"], "x_m")
    ym = _num(r["y_m"], "y_m")
    _num(r["dz_m"], "dz_m")
    if math.hypot(xm, ym) <= 0.0:
        raise ValueError("Invalid route horizontal distance")
    if "wind_ms" in r:
        if _num(r["wind_ms"], "wind_ms") < 0.0:
            raise ValueError("Invalid wind_ms")
    if "elev_base_m" in r:
        _num(r["elev_base_m"], "elev_base_m")
    if "slope_far_deg" in r:
        slope = _num(r["slope_far_deg"], "slope_far_deg")
        if not (0.0 <= slope <= 90.0):
            raise ValueError("Invalid slope_far_deg")
    for prof_key in ("terrain_m", "corridor_m"):
        if prof_key in r:
            _validate_profile(r[prof_key], prof_key)
    for opt_num in ("z_out_m", "z_in_m", "hook_s_override"):
        if opt_num in r and r[opt_num] is not None:
            v = _num(r[opt_num], opt_num)
            if opt_num == "hook_s_override" and v <= 0.0:
                raise ValueError("Invalid hook_s_override")
    sling = _num(r["sling_m"], "sling_m") if "sling_m" in r else 10.0
    clearance = _num(r["clearance_m"], "clearance_m") if "clearance_m" in r else 25.0
    if sling <= 0.0 or clearance <= sling:
        raise ValueError("Invalid sling_m or clearance_m")
    if "lateral_sd_m" in r and _num(r["lateral_sd_m"], "lateral_sd_m") < 0.0:
        raise ValueError("Invalid lateral_sd_m")


def plan(cfg, p, seed, scale=(1.0, 1.0), day_mean_shift=0.0):
    if not isinstance(cfg, dict):
        raise ValueError("cfg must be a dict")
    if set(cfg) - CFG_ALLOWED or (FORBIDDEN_KEYS & set(cfg)):
        raise ValueError("Unexpected input. Only planned task fields are allowed")
    if not all(k in cfg for k in ("model", "target_kg", "routes")):
        raise ValueError("Missing required configuration field")
    m = cfg["model"]
    if m not in ("T100", "T100S"):
        raise ValueError("Unsupported model")
    target_kg_in = _num(cfg["target_kg"], "target_kg")
    total = round(target_kg_in * 1000.0)
    routes = cfg["routes"]
    if not isinstance(routes, list) or not routes or total < len(routes):
        raise ValueError("Invalid routes or target_kg")

    start_pct = _num(cfg.get("start_pct", 100.0), "start_pct")
    reserve_pct = _num(cfg.get("reserve_pct", 10.0), "reserve_pct")
    swap = _num(cfg.get("swap_s", 90.0), "swap_s")
    if not (0.0 <= reserve_pct < start_pct <= 100.0 and 0.0 < swap < 86400.0):
        raise ValueError("Invalid battery or swap configuration")

    if "use_stochastic_battery" in cfg:
        if not isinstance(cfg["use_stochastic_battery"], bool):
            raise ValueError("use_stochastic_battery must be bool")
        use_stochastic_battery = cfg["use_stochastic_battery"]
    else:
        use_stochastic_battery = not ("start_pct" in cfg and "reserve_pct" in cfg)

    bat_params = _scale_bat_params(p["battery"], cfg.get("capacity_wh"))

    if len(scale) != 2:
        raise ValueError("scale must have 2 elements")
    scale = (_num(scale[0], "scale[0]"), _num(scale[1], "scale[1]"))
    if scale[0] <= 0.0 or scale[1] <= 0.0:
        raise ValueError("scale multipliers must be positive")
    day_mean_shift = _num(day_mean_shift, "day_mean_shift")

    first_extra_s = _num(p["first_extra_s"], "first_extra_s")
    land_extra_s = _num(p["land_extra_s"], "land_extra_s")
    sortie_overhead_s = _num(p["sortie_overhead_s"], "sortie_overhead_s")
    if first_extra_s < 0.0 or land_extra_s < 0.0 or abs((first_extra_s + land_extra_s) - sortie_overhead_s) > 1e-5:
        raise ValueError("Inconsistent sortie overhead timing parameters")

    target_kg_total = total / 1000.0
    rng = random.Random(seed)
    rows = []
    sortie = 0

    for site, r in enumerate(routes, 1):
        _validate_route(r)
        site_kg = (total // len(routes) + int(site <= total % len(routes))) / 1000.0
        bundle_weights = draw_weights(
            site_kg,
            m,
            p["weights"],
            rng.getrandbits(48),
            day_mean_shift=day_mean_shift,
        )
        group = []
        current_soc = 0.0
        sortie_start_soc = 0.0
        sortie_reserve = 0.0
        for w in bundle_weights:
            sec, wh = cost(r, w, p, target_kg=target_kg_total, extra=0.0, scale=scale)
            kw = wh * 3.6 / sec
            land_wh = kw * land_extra_s / 3.6
            if group:
                soc_after = current_soc - battery.wh_to_soc_drop(wh + land_wh, current_soc, bat_params)
                if soc_after < sortie_reserve:
                    group[-1]["last"] = True
                    group = []
            if not group:
                sortie += 1
                if use_stochastic_battery:
                    sortie_start_soc, sortie_reserve = battery.draw_sortie_battery(rng, bat_params)
                else:
                    sortie_start_soc, sortie_reserve = start_pct, reserve_pct
                first_wh = (sec + first_extra_s) * kw / 3.6
                current_soc = sortie_start_soc - battery.wh_to_soc_drop(first_wh, sortie_start_soc, bat_params)
            else:
                current_soc = current_soc - battery.wh_to_soc_drop(wh, current_soc, bat_params)
            item = dict(
                lap=len(rows) + 1,
                sortie=sortie,
                site=site,
                model=m,
                kg=w,
                first=not group,
                last=False,
                seed=rng.getrandbits(48),
                kw=kw,
                seconds=sec,
                _sortie_start_soc=sortie_start_soc,
                soc_reserve=sortie_reserve,
            )
            rows.append(item)
            group.append(item)
        group[-1]["last"] = True

    wall = 0.0
    energy = 0.0
    total_pp = 0.0
    soc = 0.0
    for a in rows:
        sortie_start_soc = a.pop("_sortie_start_soc")
        sortie_reserve = a["soc_reserve"]
        if a["first"]:
            soc = sortie_start_soc
            if a["sortie"] > 1:
                wall += swap
            a["seconds"] += first_extra_s
        if a["last"]:
            a["seconds"] += land_extra_s
        wh = a["seconds"] * a["kw"] / 3.6
        soc_end = soc - battery.wh_to_soc_drop(wh, soc, bat_params)
        a.update(
            wh=wh,
            begin_s=wall,
            begin_wh=energy,
            soc_start=soc,
            soc_end=soc_end,
            over_budget=bool(soc_end < sortie_reserve - 1e-7),
        )
        total_pp += soc - soc_end
        soc = soc_end
        wall += a["seconds"]
        energy += wh

    summary = dict(
        model=m,
        target_kg=target_kg_total,
        kg=round(math.fsum(a["kg"] for a in rows), 3),
        laps=len(rows),
        sorties=sortie,
        s=math.fsum(a["seconds"] for a in rows),
        pp=total_pp,
        wh=energy,
        wall_s=wall,
        over_budget=sum(a["over_budget"] for a in rows),
        seed=seed,
    )
    return summary, rows


def sample(cfg, p):
    """Choose an actual generated trajectory nearest the marginal medians; no observations."""
    n = cfg.get("draws", 99)
    if isinstance(n, bool) or type(n) is not int or n < 1 or n > 1001:
        raise ValueError("Invalid draw count")
    seed_in = cfg.get("seed", 44)
    if isinstance(seed_in, bool):
        raise ValueError("Invalid seed")
    rng = random.Random(seed_in)
    unc = p["uncertainty"]
    acct_effects = unc["acct_effects"]
    day_resids = unc["day_resids"]
    if not acct_effects or not day_resids:
        raise ValueError("Missing uncertainty samples")

    sims = []
    for i in range(n):
        if i == 0:
            scale = (1.0, 1.0)
            shift = 0.0
        else:
            u_dur, u_rate, u_kg = rng.choice(acct_effects)
            e_dur, e_rate, e_kg = rng.choice(day_resids)
            scale = (float(u_dur) * float(e_dur), float(u_rate) * float(e_rate))
            shift = float(u_kg) + float(e_kg)
        seed = rng.getrandbits(48)
        a, _ = plan(cfg, p, seed, scale=scale, day_mean_shift=shift)
        sims.append((a, scale, shift))

    keys = ["laps", "s", "pp", "sorties"]
    quant = {k: sorted(a[k] for a, _, _ in sims) for k in keys}
    meds = {k: _quantile(quant[k], 0.5) for k in keys}
    best, scale, shift = min(
        sims,
        key=lambda triple: sum(
            abs(triple[0][k] / meds[k] - 1.0) if meds[k] else abs(triple[0][k])
            for k in keys
        ),
    )
    a, b = plan(cfg, p, best["seed"], scale=scale, day_mean_shift=shift)
    a["scales"] = list(scale)
    a["day_mean_shift"] = shift
    for k, x in quant.items():
        for f, q in [("lo", 0.05), ("hi", 0.95)]:
            a[f + "_" + k] = _quantile(x, q)
    return a, b


def dump(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _iter_frames(cfg, rows, params=None, verify_trap=False):
    p_model = params[cfg["model"]] if params and cfg["model"] in params and isinstance(params[cfg["model"]], dict) else params
    action_profile = p_model.get("action_profile") if p_model else None
    bat_raw = p_model.get("battery") if p_model and "battery" in p_model else None
    bat_params = _scale_bat_params(bat_raw, cfg.get("capacity_wh")) if bat_raw is not None else None
    prev = None
    for a in rows:
        extra = {k: a[k] for k in ["lap", "sortie", "site", "kg"]}
        if prev and a["first"]:
            for j in range(1, math.ceil(a["begin_s"] - prev["day_s"] - 1e-8)):
                yield dict(prev, day_s=prev["day_s"] + j, phase="swap", power_kw=0.0, kg=0.0)
        points = trace(
            a,
            cfg["routes"][a["site"] - 1],
            action_profile=action_profile,
            bat_params=bat_params,
        )
        if verify_trap:
            trap = math.fsum(
                (q["t_s"] - p_pt["t_s"]) * (p_pt["power_kw"] + q["power_kw"]) / 7.2
                for p_pt, q in zip(points, points[1:])
            )
            if abs(trap - a["wh"]) >= 1e-5 or abs(points[-1]["energy_wh"] - a["wh"]) >= 1e-5:
                raise ValueError(f"Trapezoidal Wh mismatch at lap {a['lap']}: {trap} vs {a['wh']}")
        for j, r in enumerate(points):
            if prev and not a["first"] and j == 0:
                continue
            prev = dict(r, **extra, day_s=a["begin_s"] + r["t_s"], day_wh=a["begin_wh"] + r["energy_wh"])
            yield prev


def frames(cfg, rows, params=None):
    return _iter_frames(cfg, rows, params=params, verify_trap=False)


def export(cfg, summary, rows, out, params=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dump(out / "laps.csv", rows)
    sorties = []
    for i, g in groupby(rows, key=lambda a: a["sortie"]):
        q = list(g)
        sorties.append(
            dict(
                sortie=i,
                site=q[0]["site"],
                laps=len(q),
                kg=sum(a["kg"] for a in q),
                seconds=sum(a["seconds"] for a in q),
                wh=sum(a["wh"] for a in q),
                soc_end=q[-1]["soc_end"],
                over_budget=q[-1]["over_budget"],
            )
        )
    dump(out / "sorties.csv", sorties)
    with gzip.open(out / "trajectory.csv.gz", "wt", compresslevel=3, newline="") as f:
        last = -1.0
        r = None
        i = -1
        for i, r in enumerate(_iter_frames(cfg, rows, params=params, verify_trap=True)):
            if i == 0:
                w = csv.DictWriter(f, fieldnames=list(r))
                w.writeheader()
            assert r["day_s"] > last and r["day_s"] - last <= 1.00001
            last = r["day_s"]
            w.writerow({k: round(v, 7) if isinstance(v, float) else v for k, v in r.items()})
    assert r is not None and abs(last - summary["wall_s"]) < 1e-5 and abs(r["day_wh"] - summary["wh"]) < 1e-5
    (out / "summary.json").write_text(json.dumps(dict(summary, frames=i + 1), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--params", type=Path, default=Path(__file__).with_name("params_v45.json"))
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    params = json.loads(args.params.read_text())[cfg["model"]]
    summary, rows = sample(cfg, params)
    export(cfg, summary, rows, args.out, params=params)
    print(json.dumps(summary, indent=2))
