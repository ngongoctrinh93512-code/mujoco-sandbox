"""V4.5 LiPo voltage-sag energy model and empirical sortie battery cutoff model.

Runtime helpers use Python 3.10+ standard library only.
Third-party libraries (if any) are strictly forbidden at module top level.
"""

from math import isfinite
from statistics import median

NOMINAL_CAPACITY_WH = 2152.5
WH_PER_PP_HIGH = 20.4
WH_PER_PP_LOW = 18.0
SOC_KNEE_PCT = 55.0

FORBIDDEN_KEYS = frozenset({
    "margin_above_reserve_pp",
    "predicted_remaining_unclipped",
})


def _bat_consts(bat_params=None):
    if bat_params is None:
        return WH_PER_PP_HIGH, WH_PER_PP_LOW, SOC_KNEE_PCT
    wh_high = float(bat_params.get("wh_per_pp_high", WH_PER_PP_HIGH))
    wh_low = float(bat_params.get("wh_per_pp_low", WH_PER_PP_LOW))
    knee = float(bat_params.get("soc_knee_pct", SOC_KNEE_PCT))
    if not (isfinite(wh_high) and isfinite(wh_low) and isfinite(knee)):
        raise ValueError("Non-finite battery parameters")
    if wh_high <= 0.0 or wh_low <= 0.0 or not (0.0 <= knee <= 100.0):
        raise ValueError("Invalid battery physical parameters")
    return wh_high, wh_low, knee


def soc_drop_to_wh(pp, soc_start, bat_params=None):
    """Integrate effective electrical energy (Wh) from soc_start down by pp percentage points."""
    pp_f = float(pp)
    soc0 = float(soc_start)
    if not (isfinite(pp_f) and isfinite(soc0)):
        raise ValueError("Non-finite SOC input")
    if pp_f < 0.0:
        raise ValueError("SOC drop pp must be non-negative")
    if pp_f == 0.0:
        return 0.0
    wh_high, wh_low, knee = _bat_consts(bat_params)
    soc_end = soc0 - pp_f
    high_pp = max(0.0, soc0 - max(soc_end, knee))
    low_pp = max(0.0, min(soc0, knee) - soc_end)
    return float(high_pp * wh_high + low_pp * wh_low)


def wh_to_soc_drop(wh, soc_start, bat_params=None):
    """Exact continuous inverse mapping electrical Wh consumed from soc_start to SOC drop (pp)."""
    wh_f = float(wh)
    soc0 = float(soc_start)
    if not (isfinite(wh_f) and isfinite(soc0)):
        raise ValueError("Non-finite energy or SOC input")
    if wh_f < 0.0:
        raise ValueError("Consumed energy Wh must be non-negative")
    if wh_f == 0.0:
        return 0.0
    wh_high, wh_low, knee = _bat_consts(bat_params)
    if soc0 > knee:
        max_high_wh = (soc0 - knee) * wh_high
        if wh_f <= max_high_wh:
            return float(wh_f / wh_high)
        return float((soc0 - knee) + (wh_f - max_high_wh) / wh_low)
    return float(wh_f / wh_low)


def energy_budget_wh(start_pct, reserve_pct, bat_params=None):
    """Usable electrical energy (Wh) between start_pct and reserve_pct."""
    s0 = float(start_pct)
    r0 = float(reserve_pct)
    if not (isfinite(s0) and isfinite(r0)):
        raise ValueError("Non-finite battery percentage")
    return soc_drop_to_wh(max(0.0, s0 - r0), s0, bat_params)


def _quantize_pairs(pairs, max_items):
    if not pairs:
        return []
    ordered = sorted(pairs, key=lambda p: (p[0] - p[1], p[0], p[1]))
    n = len(ordered)
    if n <= max_items:
        return [[round(s, 3), round(r, 3)] for s, r in ordered]
    out = []
    for i in range(max_items):
        idx = round(i * (n - 1) / (max_items - 1))
        s, r = ordered[idx]
        out.append([round(s, 3), round(r, 3)])
    return out


def fit_battery(records, model):
    """Fit empirical SOC battery cutoff model from training fold records."""
    if hasattr(records, "to_dict"):
        rows = records.to_dict("records")
    else:
        rows = list(records)

    valid_rows = []
    for idx, row in enumerate(rows):
        if row.get("model") != model:
            continue
        has_soc = row.get("soc")
        if has_soc is None:
            has_soc = row.get("battery_has_measurement", False)
        if not bool(has_soc):
            continue
        try:
            start_pct = float(row["battery_start_pct"])
            end_pct = float(row["battery_end_pct"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (isfinite(start_pct) and isfinite(end_pct)):
            continue
        if not (0.0 <= end_pct < start_pct <= 100.0):
            continue
        used_raw = row.get("battery_used_pct")
        if used_raw is not None:
            try:
                used_pct = float(used_raw)
            except (TypeError, ValueError):
                continue
            if not isfinite(used_pct) or abs((start_pct - end_pct) - used_pct) > 1e-3:
                continue
        else:
            used_pct = start_pct - end_pct
        laps_raw = row.get("platform_laps", row.get("laps"))
        try:
            laps = float(laps_raw) if laps_raw is not None else 0.0
        except (TypeError, ValueError):
            laps = 0.0
        valid_rows.append(
            (
                row.get("day"),
                row.get("site_id"),
                str(row.get("datetime_bjt", "")),
                idx,
                start_pct,
                end_pct,
                used_pct,
                laps,
            )
        )

    if not valid_rows:
        raise ValueError(f"No eligible SOC battery records for {model}")

    starts = [r[4] for r in valid_rows]
    ends = [r[5] for r in valid_rows]
    usables = [r[4] - r[5] for r in valid_rows]

    start_med = round(float(median(starts)), 4)
    end_med = round(float(median(ends)), 4)
    usable_med = round(float(median(usables)), 4)

    # Exclude last sortie on each (day, site_id) when grouping fields exist
    # so partial final-task landings do not bias the reserve floor.
    has_grouping = all(r[0] is not None and r[1] is not None for r in valid_rows)
    if has_grouping:
        ordered = sorted(valid_rows, key=lambda r: (r[0], r[1], r[2], r[3]))
        non_terminal = []
        for i, r in enumerate(ordered):
            if i + 1 < len(ordered) and ordered[i + 1][0] == r[0] and ordered[i + 1][1] == r[1]:
                non_terminal.append(r)
        source_rows = non_terminal if len(non_terminal) >= 20 else valid_rows
    else:
        source_rows = valid_rows

    # Calibrate pre-lap reserve decision threshold from post-quantization landing SOC:
    # A pilot stops before the next lap breaches reserve, leaving ~0.5 * pp_per_lap unused.
    reserve_pairs = []
    for r in source_rows:
        s_pct, e_pct, used_pct, laps = r[4], r[5], r[6], r[7]
        half_lap = min(0.5 * (used_pct / laps), 8.0) if (isfinite(laps) and laps > 0.0) else 7.5
        res_pct = max(6.0, min(s_pct - 5.0, e_pct - half_lap))
        if 0.0 <= res_pct < s_pct <= 100.0:
            reserve_pairs.append((s_pct, res_pct))

    if not reserve_pairs:
        reserve_pairs = [(s, max(0.0, min(s - 1.0, e))) for s, e in zip(starts, ends)]

    stop_samples = _quantize_pairs(reserve_pairs, 200)
    start_pairs = _quantize_pairs(list(zip(starts, ends)), 50)

    out = dict(
        start_pairs=start_pairs,
        stop_samples=stop_samples,
        start_med=start_med,
        end_med=end_med,
        usable_med=usable_med,
        wh_per_pp_high=WH_PER_PP_HIGH,
        wh_per_pp_low=WH_PER_PP_LOW,
        soc_knee_pct=SOC_KNEE_PCT,
        nominal_capacity_wh=NOMINAL_CAPACITY_WH,
    )
    assert FORBIDDEN_KEYS.isdisjoint(out)
    return out


def draw_sortie_battery(rng, bat_params):
    """Sample (start_pct, reserve_pct) for a sortie using Python stdlib Random."""
    samples = bat_params.get("stop_samples") if bat_params else None
    if not samples:
        raise ValueError("Empty stop_samples in battery parameters")
    pair = rng.choice(samples)
    start_pct = float(pair[0])
    stop_pct = float(pair[1])
    if not (isfinite(start_pct) and isfinite(stop_pct) and 0.0 <= stop_pct < start_pct <= 100.0):
        raise ValueError(f"Invalid sortie battery sample: {(start_pct, stop_pct)}")
    return start_pct, stop_pct
