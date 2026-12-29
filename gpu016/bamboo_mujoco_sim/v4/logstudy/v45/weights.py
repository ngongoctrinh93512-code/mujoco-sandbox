"""Conditional hierarchical daily bundle generator. All scalars are in kg except integer mass accounting (g).

Pure Python 3.10+ standard library only.
"""
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from math import isfinite, sqrt
from random import Random
from statistics import median

CAP_G = {"T100": 83400, "T100S": 93400}


def _cap(model):
    if model not in CAP_G:
        raise ValueError("Unknown model. Supply T100 or T100S")
    return CAP_G[model]


def _mad(xs):
    mid = median(xs)
    return 1.4826 * median(abs(x - mid) for x in xs)


def fit_weights(records, model):
    """Fit hierarchical account, day, and sortie-average load statistics on training records only."""
    if hasattr(records, "to_dict"):
        records = records.to_dict("records")

    cap = _cap(model) / 1000.0
    days = defaultdict(list)
    day_acct = {}
    rejected = above = 0
    for row in records:
        if row.get("model") != model:
            continue
        try:
            laps_raw = row["laps"] if "laps" in row else row["platform_laps"]
            kg_raw = row["kg"] if "kg" in row else row["net_payload_kg"]
            n, kg = float(laps_raw), float(kg_raw)
        except (KeyError, ValueError, TypeError):
            rejected += 1
            continue
        if not (n > 0 and n.is_integer() and isfinite(kg) and 0 < kg / n <= cap):
            rejected += 1
            above += int(n > 0 and isfinite(kg) and kg / n > cap)
            continue
        acct = row.get("account_fe", row.get("account"))
        if acct is not None and isinstance(acct, float) and not isfinite(acct):
            acct = None
        day_key = (acct, row["day"]) if acct is not None else row["day"]
        days[day_key].append((kg / n, int(n)))
        if acct is not None:
            day_acct[day_key] = acct

    if not days:
        raise ValueError("No eligible training records for " + model)

    day_means, residuals, lengths = [], [], []
    acct_day_means = defaultdict(list)
    for day_key, a in days.items():
        loops = sum(n for _, n in a)
        center = sum(v * n for v, n in a) / loops
        day_means.append(center)
        if day_key in day_acct:
            acct_day_means[day_acct[day_key]].append(center)
        if len(a) > 1:
            residuals.extend(v - center for v, _ in a)
        lengths.extend(n for _, n in a)

    mu = median(day_means)
    if len(acct_day_means) >= 3:
        acct_meds = {acct: median(vals) for acct, vals in acct_day_means.items()}
        acct_sd = _mad(list(acct_meds.values()))
        within_devs = [
            dm - acct_meds[acct]
            for acct, vals in acct_day_means.items()
            for dm in vals
        ]
        spread = _mad(within_devs) if len(within_devs) >= 3 else (_mad(day_means) if len(day_means) >= 3 else 0.0)
    else:
        acct_sd = 0.0
        spread = _mad(day_means) if len(day_means) >= 3 else 0.0

    resid = _mad(residuals) if len(residuals) >= 3 else 0.0
    mean_n = median(lengths)
    return dict(
        version=2,
        model=model,
        cap_kg=cap,
        mean_kg=mu,
        acct_sd_kg=acct_sd,
        day_sd_kg=spread,
        sortie_sd_kg=resid,
        block_size=max(1, round(mean_n)),
        independent_fraction=0.5,
        accounts=len(acct_day_means),
        days=len(day_means),
        sorties=len(lengths),
        excluded=rejected,
        above_cap=above,
    )


def _bounded(rng, center, sd, cap):
    center = max(1e-3, min(center, cap - 0.001))
    if sd <= 0.0:
        return center
    sd = min(sd, center / 3.0, (cap - center) / 1.25)
    if sd <= 0.0:
        return center
    t = center * (cap - center) / sd**2 - 1.0
    if t <= 0.0:
        return center
    a = t * center / cap
    b = t * (1.0 - center / cap)
    if a <= 0.0 or b <= 0.0:
        return center
    return cap * rng.betavariate(a, b)


def draw_weights(target_kg, model, params, seed, day_mean_shift=0.0):
    """Generate successive bundle weights, preserving exact gram conservation."""
    cap_g = _cap(model)
    cap = cap_g / 1000.0
    if params["model"] != model or params["cap_kg"] != cap:
        raise ValueError("Load calibration and airframe mismatch")
    raw = Decimal(str(target_kg))
    if not raw.is_finite() or raw < 0:
        raise ValueError("Expected a finite non-negative target")
    shift = float(day_mean_shift)
    if not isfinite(shift):
        raise ValueError("Expected a finite day_mean_shift")
    total = int((raw * 1000).to_integral_value(rounding=ROUND_HALF_UP))
    if not total:
        return []
    mu, ds, rs, f = (
        float(params[k])
        for k in ("mean_kg", "day_sd_kg", "sortie_sd_kg", "independent_fraction")
    )
    size = int(params["block_size"])
    if not (
        0 < mu <= cap
        and 0 <= f <= 1
        and 0 <= ds < float("inf")
        and 0 <= rs < float("inf")
        and size >= 1
    ):
        raise ValueError("Invalid load calibration")
    rng = Random(int(seed))
    center = max(1.0, min(cap - 0.05, mu + shift))
    day = _bounded(rng, center, ds, cap)
    group_sd = rs * sqrt(1.0 - f)
    each_sd = rs * sqrt(f * size)
    weights = []
    remaining = total
    while remaining > 0:
        if len(weights) % size == 0:
            group = _bounded(rng, day, group_sd, cap)
        draw = max(1, min(cap_g, round(_bounded(rng, group, each_sd, cap) * 1000)))
        if remaining >= draw * 1.5:
            weights.append(draw)
            remaining -= draw
            continue
        width = min(4, len(weights))
        prev = weights[-width:] if width else []
        chunk = remaining + sum(prev)
        draws = prev + [draw]
        if chunk > len(draws) * cap_g or chunk > sum(draws) * 1.10:
            draws.append(draw)
        if width:
            del weights[-width:]
        settled = [0] * len(draws)
        free = list(range(len(draws)))
        while free:
            denom = sum(draws[i] for i in free)
            saturated = [i for i in free if chunk * draws[i] >= cap_g * denom]
            if saturated:
                for i in saturated:
                    settled[i] = cap_g
                    free.remove(i)
                    chunk -= cap_g
                continue
            for i in free:
                settled[i] = (chunk * draws[i]) // denom
            extra = chunk - sum(settled[i] for i in free)
            for i in sorted(free, key=lambda i: chunk * draws[i] % denom, reverse=True)[:extra]:
                settled[i] += 1
            break
        weights.extend(w for w in settled if w)
        remaining = 0
    assert sum(weights) == total and all(0 < w <= cap_g for w in weights)
    return [g / 1000.0 for g in weights]
