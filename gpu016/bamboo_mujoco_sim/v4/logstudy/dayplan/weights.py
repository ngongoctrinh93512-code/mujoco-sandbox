"""Conditional daily bundle generator. All scalars are in kg except integer mass accounting (g)."""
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
    """Fit day and sortie-average statistics on this model's training records only.

    A sortie can include several loops. Its mean load is NOT an individual bundle.
    A latent block of nearby loops represents load correlation, not a battery swap.
    """
    cap = _cap(model) / 1000
    days = defaultdict(list)
    rejected = above = 0
    for row in records:
        if row["model"] != model:
            continue
        try:
            n, kg = float(row["laps"]), float(row["kg"])
        except (ValueError, TypeError):
            rejected += 1
            continue
        if not (n > 0 and n.is_integer() and isfinite(kg) and 0 < kg / n <= cap):
            rejected += 1
            above += int(n > 0 and isfinite(kg) and kg / n > cap)
            continue
        days[row["day"]].append((kg / n, int(n)))
    if not days:
        raise ValueError("No eligible training records for " + model)
    # One representative observation per day. Median of daily means remains
    # robust if a few days are extremely short or involve only partial loads.
    day_means, residuals, lengths = [], [], []
    for a in days.values():
        loops = sum(n for _, n in a)
        center = sum(v * n for v, n in a) / loops
        day_means.append(center)
        if len(a) > 1:
            residuals.extend(v - center for v, _ in a)
        lengths.extend(n for _, n in a)
    mu = median(day_means)
    spread = _mad(day_means) if len(day_means) >= 3 else 0.0
    resid = _mad(residuals) if len(residuals) >= 3 else 0.0
    mean_n = median(lengths)
    # Provisional variance decomposition: half the variance in a sortie mean
    # is attributed to common conditions, half to independent bundles.
    return dict(version=1, model=model, cap_kg=cap, mean_kg=mu, day_sd_kg=spread,
                sortie_sd_kg=resid, block_size=max(1, round(mean_n)),
                independent_fraction=0.5, days=len(day_means), sorties=len(lengths),
                excluded=rejected, above_cap=above)


def _bounded(rng, center, sd, cap):
    # A beta distribution puts no point mass at the upper limit. Cap the local
    # variance below the Bernoulli bound, including when near the boundary.
    center = min(center, cap - 0.001)
    if sd == 0:
        return center
    sd = min(sd, center / 3, (cap - center) / 1.25)
    t = center * (cap - center) / sd**2 - 1
    return cap * rng.betavariate(t * center / cap, t * (1 - center / cap))


def draw_weights(target_kg, model, params, seed):
    """Generate successive bundle weights, using no actual count or test outcomes.

    Round once to the nearest gram, then close the last several bundles
    proportionally. This keeps a tiny remainder from becoming a separate load.
    """
    cap_g = _cap(model)
    cap = cap_g / 1000
    if params["model"] != model or params["cap_kg"] != cap:
        raise ValueError("Load calibration and airframe mismatch")
    raw = Decimal(str(target_kg))
    if not raw.is_finite() or raw < 0:
        raise ValueError("Expected a finite non-negative target")
    total = int((raw * 1000).to_integral_value(rounding=ROUND_HALF_UP))
    if not total:
        return []
    mu, ds, rs, f = (float(params[k]) for k in
                     ("mean_kg", "day_sd_kg", "sortie_sd_kg", "independent_fraction"))
    size = int(params["block_size"])
    if not (0 < mu <= cap and 0 <= f <= 1 and 0 <= ds < float("inf")
            and 0 <= rs < float("inf") and size >= 1):
        raise ValueError("Invalid load calibration")
    rng = Random(int(seed))
    day = _bounded(rng, mu, ds, cap)
    group_sd = rs * sqrt(1 - f)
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
        # If possible, finish with this bundle; rebalance a short final block.
        width = min(4, len(weights))
        prev = weights[-width:] if width else []
        chunk = remaining + sum(prev)
        draws = prev + [draw]
        if chunk > len(draws) * cap_g or chunk > sum(draws) * 1.10:
            draws.append(draw)
        if width:
            del weights[-width:]
        # Integer proportional allocation with saturation and largest remainders.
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
    return [g / 1000 for g in weights]
