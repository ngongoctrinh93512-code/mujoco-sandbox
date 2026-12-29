"""Reconstruct a V4.5 flight trajectory one round trip at a time in a local ENU frame.

Pure Python 3.10+ standard library only during inference (no numpy/pandas/scipy).
All heights are relative to A (takeoff pad at road). Positive cross-track is left
when looking from A to B. Missing terrain implies a linear slope between A and B.
"""
from bisect import bisect_right
from math import ceil, cos, exp, fsum, hypot, isfinite, pi, sin, sqrt
from random import Random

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

EMPTY_MASSES_KG = {
    "T100": 64.9,
    "T100S": 54.9,
    None: 60.0,
}

# Built-in empirical defaults matching action_profile_defaults.json (used when action_profile is None)
BUILTIN_ACTION_PROFILES = {
    "T100": {
        "arming_s": 8.45,
        "v_cruise_max": 13.37,
        "v_cruise_accel": 2.0,
        "v_up_max": 4.1,
        "v_dn_max": 4.0,
        "h_out_margin_m": 30.8,
        "h_in_margin_m": 38.2,
        "h_pick_margin_m": 10.0,
        "hook_first_s": 21.3,
        "hook_repeat_s": 13.9,
        "release_s": 8.6,
        "land_s": 16.0,
        "d_cruise_scale": 1.05,
    },
    "T100S": {
        "arming_s": 8.1,
        "v_cruise_max": 13.74,
        "v_cruise_accel": 2.13,
        "v_up_max": 4.05,
        "v_dn_max": 4.08,
        "h_out_margin_m": 40.0,
        "h_in_margin_m": 49.0,
        "h_pick_margin_m": 12.5,
        "hook_first_s": 26.0,
        "hook_repeat_s": 20.0,
        "release_s": 11.1,
        "land_s": 16.0,
        "d_cruise_scale": 1.05,
    },
    None: {
        "arming_s": 8.3,
        "v_cruise_max": 13.0,
        "v_cruise_accel": 2.0,
        "v_up_max": 4.0,
        "v_dn_max": 4.0,
        "h_out_margin_m": 30.0,
        "h_in_margin_m": 38.0,
        "h_pick_margin_m": 10.0,
        "hook_first_s": 20.0,
        "hook_repeat_s": 14.0,
        "release_s": 9.5,
        "land_s": 15.0,
        "d_cruise_scale": 1.03,
    },
}


def _num(val, name):
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Expected numeric {name}")
    f = float(val)
    if not isfinite(f):
        raise ValueError(f"Non-finite {name}")
    return f


def _profile(values, start, stop, preserve_stop=False):
    if values is None:
        return (start, stop)
    if isinstance(values, (str, bytes)) or not hasattr(values, "__len__"):
        raise ValueError("Expected sequence for profile")
    p = tuple(_num(v, "profile") for v in values)
    if len(p) < 2:
        raise ValueError("Expected two or more finite profile values")
    if preserve_stop:
        stop = p[-1]
    n = len(p) - 1
    return (
        start,
        *(
            v + (start - p[0]) * (1.0 - i / n) + (stop - p[-1]) * (i / n)
            for i, v in enumerate(p[1:-1], 1)
        ),
        stop,
    )


def _z_override_profile(val, n_pts, fallback_pts):
    if val is None:
        return fallback_pts
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = _num(val, "z_override")
        return [f] * n_pts
    if isinstance(val, (str, bytes)) or not hasattr(val, "__len__"):
        raise ValueError("Invalid z override profile")
    p = tuple(_num(v, "z_override") for v in val)
    if len(p) < 2:
        raise ValueError("Expected two or more values in z override")
    return [_interp(p, i / (n_pts - 1)) for i in range(n_pts)]


def _interp(values, s):
    s_c = min(1.0, max(0.0, s))
    x = s_c * (len(values) - 1)
    i = min(int(x), len(values) - 2)
    return values[i] + (x - i) * (values[i + 1] - values[i])


def _upper_envelope(vals):
    """Upper convex hull of (i, vals[i]) so cruise tracks ridges without diving into gullies."""
    pts = list(enumerate(vals))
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
    xs = [p[0] for p in hull]
    ys = [p[1] for p in hull]
    out = []
    j = 0
    for i in range(len(vals)):
        while j + 1 < len(xs) and xs[j + 1] < i:
            j += 1
        if i == xs[j] or j + 1 >= len(xs):
            out.append(ys[j])
        else:
            out.append(ys[j] + ((i - xs[j]) / (xs[j + 1] - xs[j])) * (ys[j + 1] - ys[j]))
    return tuple(out)


def _ramp(u, r):
    """Unit displacement and its derivative with smooth acceleration ramps."""
    if u <= 0.0:
        return 0.0, 0.0
    if u >= 1.0:
        return 1.0, 0.0
    if u > 0.5:
        x, v = _ramp(1.0 - u, r)
        return 1.0 - x, v
    if r <= 1e-6:
        return u, 1.0
    if u >= r:
        return (u - r * 0.5) / (1.0 - r), 1.0 / (1.0 - r)
    q = u / r
    return r * q**3 * (1.0 - 0.5 * q) / (1.0 - r), q * q * (3.0 - 2.0 * q) / (1.0 - r)


def _spline(t, values):
    """Shape-preserving Hermite interpolation in travel-time coordinates."""
    h = [max(b - a, 1e-9) for a, b in zip(t, t[1:])]
    slope = [(b - a) / dt for a, b, dt in zip(values, values[1:], h)]
    tangents = [slope[0]]
    for i, (a, b) in enumerate(zip(slope, slope[1:])):
        w, v = 2.0 * h[i + 1] + h[i], h[i + 1] + 2.0 * h[i]
        tangents.append((w + v) / (w / a + v / b) if a * b > 0.0 else 0.0)
    tangents.append(slope[-1])

    def at(s):
        s_c = min(t[-1], max(t[0], s))
        i = min(max(bisect_right(t, s_c) - 1, 0), len(h) - 1)
        u = (s_c - t[i]) / h[i]
        a = tangents[i]
        b = 3.0 * slope[i] - 2.0 * a - tangents[i + 1]
        c = a + tangents[i + 1] - 2.0 * slope[i]
        return values[i] + h[i] * u * (a + u * (b + u * c)), a + u * (2.0 * b + u * 3.0 * c)

    return at


def _corridor(distance, terrain, offsets_out, offsets_in, sd, rng):
    a, b = rng.gauss(0.0, sd), rng.gauss(0.0, sd)
    n_base = max(21, ceil(distance / 12.0) + 1)
    grids = (n_base - 1, len(terrain) - 1, len(offsets_out) - 1, len(offsets_in) - 1)
    knots = sorted({i / n for n in grids for i in range(1, n + 1)})
    t = [0.0]
    along = [0.0]
    cross_out = [offsets_out[0]]
    cross_in = [offsets_in[0]]
    ground = [terrain[0]]
    for s in knots:
        pert = sin(pi * s) * (a + b * (2.0 * s - 1.0)) if s < 1.0 else 0.0
        yo = _interp(offsets_out, s) + pert
        yi = _interp(offsets_in, s) + pert
        z = _interp(terrain, s)
        ymid = 0.5 * (yo + yi)
        ymid_prev = 0.5 * (cross_out[-1] + cross_in[-1])
        t.append(t[-1] + max(hypot(distance * s - along[-1], ymid - ymid_prev) / 12.0, abs(z - ground[-1]) / 4.0, 1e-6))
        along.append(distance * s)
        cross_out.append(yo)
        cross_in.append(yi)
        ground.append(z)
    length = t[-1]
    t_norm = [x / length for x in t]
    return (
        length,
        t_norm,
        _spline(t_norm, along),
        _spline(t_norm, cross_out),
        _spline(t_norm, cross_in),
        _spline(t_norm, ground),
    )


def _sway(offset, speed, acc, dt, omega):
    """Exact damped linear pendulum update for a constant support acceleration."""
    decay = 0.32 * omega
    wd = sqrt(max(1e-9, omega**2 - decay**2))
    equilibrium = -acc / (omega**2)
    u = offset - equilibrium
    c, s = cos(wd * dt), sin(wd * dt) / wd
    k = exp(-decay * dt)
    return (
        equilibrium + k * (u * c + (speed + decay * u) * s),
        k * (speed * c - (omega**2 * u + decay * speed) * s),
    )


def _soc_at_energy(energy_wh, total_wh, soc0, soc1, bat_params):
    if total_wh <= 0.0:
        return soc1
    frac = min(1.0, max(0.0, energy_wh / total_wh))
    if not bat_params:
        return soc0 + (soc1 - soc0) * frac
    wh_hi = bat_params.get("wh_per_pp_high")
    wh_lo = bat_params.get("wh_per_pp_low")
    knee = bat_params.get("soc_knee_pct")
    if (
        wh_hi is None
        or wh_lo is None
        or knee is None
        or wh_hi <= 0.0
        or wh_lo <= 0.0
        or abs(wh_hi - wh_lo) <= 1e-9
    ):
        return soc0 + (soc1 - soc0) * frac
    # Map consumed energy through piecewise two-slope Wh/pp curve, anchored at soc0 and soc1.
    def raw_drop(wh):
        if soc0 <= knee:
            return wh / wh_lo
        wh_to_knee = (soc0 - knee) * wh_hi
        if wh <= wh_to_knee:
            return wh / wh_hi
        return (soc0 - knee) + (wh - wh_to_knee) / wh_lo

    d_tot = raw_drop(total_wh)
    if d_tot <= 0.0:
        return soc0 + (soc1 - soc0) * frac
    return soc0 + (soc1 - soc0) * (raw_drop(energy_wh) / d_tot)


def trace(lap, route, action_profile=None, bat_params=None):
    """Return time-ordered rows at 1 Hz plus exact phase boundaries."""
    if not isinstance(route, dict):
        raise ValueError("route must be a dict")
    if (set(route) - ROUTE_ALLOWED) or (FORBIDDEN_KEYS & set(route)):
        raise ValueError("Unexpected or forbidden route field")
    if not all(k in route for k in ("x_m", "y_m", "dz_m")):
        raise ValueError("Missing required route geometry field")

    kg, duration, energy, soc0, soc1 = (
        _num(lap[k], k) for k in ("kg", "seconds", "wh", "soc_start", "soc_end")
    )
    first, last = bool(lap["first"]), bool(lap["last"])
    rng = Random(int(lap["seed"]))
    bx, by, dz = (_num(route[k], k) for k in ("x_m", "y_m", "dz_m"))
    length = _num(route.get("sling_m", 10.0), "sling_m")
    clearance_given = "clearance_m" in route and route["clearance_m"] is not None
    clearance = _num(route.get("clearance_m", 25.0), "clearance_m")
    if "wind_ms" in route and route["wind_ms"] is not None:
        if _num(route["wind_ms"], "wind_ms") < 0.0:
            raise ValueError("Invalid wind_ms")
    if "slope_far_deg" in route and route["slope_far_deg"] is not None:
        sl = _num(route["slope_far_deg"], "slope_far_deg")
        if not (0.0 <= sl <= 90.0):
            raise ValueError("Invalid slope_far_deg")
    if "elev_base_m" in route and route["elev_base_m"] is not None:
        _num(route["elev_base_m"], "elev_base_m")

    corridor_raw = route.get("corridor_m")
    sd_default = 0.75 if corridor_raw is not None else 1.8
    sd = _num(route.get("lateral_sd_m", sd_default), "lateral_sd_m")
    model = lap.get("model")
    if model not in EMPTY_MASSES_KG:
        raise ValueError("Unsupported airframe")
    empty = EMPTY_MASSES_KG[model]

    distance = hypot(bx, by)
    if min(kg, duration, energy, distance, length, empty) <= 0.0 or sd < 0.0 or clearance <= length:
        raise ValueError("Positive task dimensions and clearance above sling length required")
    if soc1 > soc0:
        raise ValueError("SOC must not rise within a transport lap")

    hook_override = route.get("hook_s_override")
    if hook_override is not None:
        hook_override = _num(hook_override, "hook_s_override")
        if hook_override <= 0.0:
            raise ValueError("hook_s_override must be positive")

    ap = dict(BUILTIN_ACTION_PROFILES[model])
    if action_profile is not None:
        for k, v in action_profile.items():
            if v is not None:
                ap[k] = float(v)

    ux, uy = bx / distance, by / distance
    terrain = _profile(route.get("terrain_m"), 0.0, dz)
    if isinstance(corridor_raw, dict):
        offsets_out = _profile(corridor_raw.get("out"), 0.0, 0.0, preserve_stop=True)
        offsets_in = _profile(corridor_raw.get("in"), 0.0, 0.0, preserve_stop=True)
    else:
        offsets_out = _profile(corridor_raw, 0.0, 0.0, preserve_stop=True)
        offsets_in = offsets_out

    travel, t_norm, along_at, cross_out_at, cross_in_at, ground_at = _corridor(
        distance, terrain, offsets_out, offsets_in, sd, rng
    )

    # Sample terrain and upper ridge envelope along travel-time knots
    n_knots = len(t_norm)
    s_knots = [along_at(tn)[0] / distance for tn in t_norm]
    g_knots = [ground_at(tn)[0] for tn in t_norm]
    env_knots = _upper_envelope(g_knots)
    crest = max(0.0, dz, max(env_knots))

    z_out_override = route.get("z_out_m")
    z_in_override = route.get("z_in_m")

    # Determine cruise altitude profiles along t_norm knots
    if clearance_given and action_profile is None and z_out_override is None and z_in_override is None:
        z_out_knots = [g + clearance for g in g_knots]
        z_in_knots = [g + clearance for g in g_knots]
        z_pick = dz + length
        z_rel = length
    else:
        h_out_m = float(ap["h_out_margin_m"])
        h_in_m = float(ap["h_in_margin_m"])
        h_pick = max(length, float(ap["h_pick_margin_m"]))
        is_t100s = (model == "T100S")
        span_arch = min(15.0, 0.03 * max(0.0, distance - 200.0))

        z_out_knots = []
        z_in_knots = []
        if is_t100s:
            z_a_out = max(h_out_m, 42.0)
            z_b_out = max(dz + h_out_m * 0.85, crest + h_out_m * 0.85, 72.0 if dz >= 0.0 else crest + h_out_m * 0.85)
            z_b_in = max(dz + h_in_m * 0.85, crest + h_in_m * 0.85, 78.0 if dz >= 0.0 else crest + h_in_m * 0.85)
            z_a_in = max(h_in_m + 4.0, 0.68 * z_b_in)
            for s, e, g in zip(s_knots, env_knots, g_knots):
                bridge_out = z_a_out + (z_b_out - z_a_out) * s
                zo = max(g + length + 2.0, e + h_out_m * 0.82, bridge_out + 4.0 * sin(pi * s))
                bridge_in = z_a_in + (z_b_in - z_a_in) * (s ** 0.45)
                zi = max(g + length + 2.0, e + h_in_m * 0.82, bridge_in)
                z_out_knots.append(zo)
                z_in_knots.append(zi)
        else:
            z_a_out = max(22.0, h_out_m * 0.85)
            z_b_out = dz + h_out_m * 0.90
            z_b_in = dz + h_in_m * 0.90
            z_a_in = max(h_in_m * 0.85, 32.0)
            for s, e, g in zip(s_knots, env_knots, g_knots):
                if dz < -5.0:
                    zo = max(g + length + 2.0, e + h_out_m * 0.85, z_b_out + (z_a_out - z_b_out) * ((1.0 - s) ** 0.55)) + span_arch * sin(pi * s)
                    zi = max(g + length + 2.0, e + h_in_m * 0.72, z_b_out + (z_a_in - z_b_out) * s) + 0.5 * span_arch * sin(pi * s)
                else:
                    zo = max(g + length + 2.0, e + h_out_m * 0.82, z_a_out + (z_b_out - z_a_out) * s) + span_arch * sin(pi * s)
                    zi = max(g + length + 2.0, e + h_in_m * 0.85, z_a_in + (z_b_in - z_a_in) * (s ** 0.55)) + span_arch * sin(pi * s)
                z_out_knots.append(zo)
                z_in_knots.append(zi)
        z_pick = dz + h_pick
        z_rel = length

    if z_out_override is not None:
        raw_out = _z_override_profile(z_out_override, n_knots, z_out_knots)
        z_out_knots = [max(g + length, v) for g, v in zip(g_knots, raw_out)]
    if z_in_override is not None:
        raw_in = _z_override_profile(z_in_override, n_knots, z_in_knots)
        z_in_knots = [max(g + length, v) for g, v in zip(g_knots, raw_in)]

    z_a_out0 = z_out_knots[0]
    z_b_out1 = z_out_knots[-1]
    z_b_in1 = z_in_knots[-1]
    z_a_in0 = z_in_knots[0]
    z_pick = max(dz + length, min(z_pick, z_b_out1, z_b_in1))
    z_rel = max(length, min(z_rel, z_a_in0, z_a_out0))

    zout_at = _spline(t_norm, z_out_knots)
    zin_at = _spline(t_norm, z_in_knots)

    # Kinematic nominal phase durations
    v_max = max(3.0, float(ap["v_cruise_max"]))
    accel = max(0.5, float(ap["v_cruise_accel"]))
    v_up = max(1.0, float(ap["v_up_max"]))
    v_dn = max(1.0, float(ap["v_dn_max"]))
    d_scale = max(1.0, float(ap.get("d_cruise_scale", 1.02)))
    d_eff = travel * d_scale
    v_cap = min(v_max, sqrt(max(1.0, accel * d_eff)))
    t_ramp = v_cap / accel
    t_cruise_nom = d_eff / v_cap + t_ramp
    ramp_frac = min(0.45, max(0.08, t_ramp / max(t_cruise_nom, 1e-3)))

    t_arm = max(0.2, float(ap["arming_s"])) if first else 0.0
    t_to = (max(0.0, z_a_out0) / v_up + 1.0) if first else (max(0.0, z_a_out0 - z_rel) / v_up + 1.0)
    t_dp = max(0.0, z_b_out1 - z_pick) / v_dn + 1.5
    t_hook = float(hook_override) if hook_override is not None else float(ap["hook_first_s"] if first else ap["hook_repeat_s"])
    t_lift = max(0.0, z_b_in1 - z_pick) / v_up + 1.5
    t_dd = max(0.0, z_a_in0 - z_rel) / v_dn + 1.5
    t_rel = max(1.0, float(ap["release_s"]))
    t_land = max(1.5, float(ap["land_s"])) if last else 0.0

    phases = []
    if first:
        phases.append(("arming", t_arm))
    phases.extend([
        ("takeoff" if first else "reclimb", t_to),
        ("empty_cruise", t_cruise_nom),
        ("descend_pickup", t_dp),
        ("hook", t_hook),
        ("lift", t_lift),
        ("loaded_cruise", t_cruise_nom),
        ("descend_drop", t_dd),
        ("release", t_rel),
    ])
    if last:
        phases.append(("land", t_land))

    # Reconcile total nominal time to requested lap['seconds']
    durs = dict(phases)
    total_nom = fsum(durs.values())
    c_scale = min(1.333, max(0.74, duration / total_nom))
    durs["empty_cruise"] *= c_scale
    durs["loaded_cruise"] *= c_scale
    rem = duration - fsum(durs.values())

    # Absorb remaining residual smoothly into dwell & vertical hover phases
    if hook_override is not None:
        hover_keys = [k for k in ("release", "takeoff", "reclimb", "land") if k in durs]
    else:
        hover_keys = [k for k in ("hook", "release", "takeoff", "reclimb", "land") if k in durs]
    hover_sum = fsum(durs[k] for k in hover_keys)
    min_hover = 0.5
    if hover_keys and hover_sum + rem >= min_hover * len(hover_keys):
        for k in hover_keys:
            durs[k] = max(min_hover, durs[k] + rem * (durs[k] / max(hover_sum, 1e-6)))
        # Correct tiny floor clamping drift if any
        drift = duration - fsum(durs.values())
        if abs(drift) > 1e-9:
            durs[hover_keys[0]] += drift
    else:
        fac = duration / total_nom
        for k in durs:
            durs[k] *= fac

    ends = [0.0]
    for name, _ in phases:
        ends.append(ends[-1] + durs[name])
    ends[-1] = duration

    phase_idx = {name: i for i, (name, _) in enumerate(phases)}
    descend_drop_end = ends[phase_idx["descend_drop"] + 1]
    bx_end = ux * distance - uy * offsets_out[-1]
    by_end = uy * distance + ux * offsets_out[-1]

    # 1 Hz ticks plus exact phase boundaries (avoid duplicate nearly-identical timestamps)
    ticks = [float(i) for i in range(1, ceil(duration)) if all(abs(i - e) > 1e-8 for e in ends)]
    times = sorted(ticks + ends)

    rows = []
    omega = sqrt(9.81 / length)
    dx = dy = sx = sy = 0.0
    for t in times:
        j = min(max(bisect_right(ends, t) - 1, 0), len(phases) - 1)
        phase = phases[j][0]
        interval = max(ends[j + 1] - ends[j], 1e-9)
        u = min(1.0, max(0.0, (t - ends[j]) / interval))

        if phase == "arming":
            x = y = z = vx = vy = vz = ground = 0.0
        elif phase in ("empty_cruise", "loaded_cruise"):
            f, rate = _ramp(u, ramp_frac)
            rate /= interval
            if phase == "loaded_cruise":
                f, rate = 1.0 - f, -rate
            a, da = along_at(f)
            b, db = (cross_out_at(f) if phase == "empty_cruise" else cross_in_at(f))
            ground, _ = ground_at(f)
            z, dz_df = (zout_at(f) if phase == "empty_cruise" else zin_at(f))
            x, y = ux * a - uy * b, uy * a + ux * b
            vx, vy = (ux * da - uy * db) * rate, (uy * da + ux * db) * rate
            vz = dz_df * rate
        else:
            f, rate = _ramp(u, 0.30)
            rate /= interval
            if phase in ("descend_pickup", "hook", "lift"):
                x, y, ground = bx_end, by_end, dz
            else:
                x, y, ground = 0.0, 0.0, 0.0
            vx = vy = 0.0
            start_z, stop_z = {
                "takeoff": (0.0, z_a_out0),
                "reclimb": (z_rel, z_a_out0),
                "descend_pickup": (z_b_out1, z_pick),
                "hook": (z_pick, z_pick),
                "lift": (z_pick, z_b_in1),
                "descend_drop": (z_a_in0, z_rel),
                "release": (z_rel, z_rel),
                "land": (z_rel, 0.0),
            }[phase]
            z = start_z + (stop_z - start_z) * f
            vz = (stop_z - start_z) * rate

        if rows:
            prev = rows[-1]
            dt = t - prev["t_s"]
            if dt > 0.0:
                dx, sx = _sway(dx, sx, (vx - prev["vx_ms"]) / dt, dt, omega)
                dy, sy = _sway(dy, sy, (vy - prev["vy_ms"]) / dt, dt, omega)
        if phase in ("arming", "hook", "release", "land"):
            dx = sx = dy = sy = 0.0

        scale = (1.0 - f) if phase in ("descend_pickup", "descend_drop") else 1.0
        scale *= length / hypot(length, dx, dy)
        hx, hy = x + dx * scale, y + dy * scale
        if phase == "arming":
            hz = 0.0
        else:
            hz = max(ground, z - sqrt(max(0.0, length**2 - (dx * scale) ** 2 - (dy * scale) ** 2)))

        attached = phase in ("lift", "loaded_cruise", "descend_drop") or (abs(t - descend_drop_end) <= 1e-12)
        mass = kg if attached else 0.0
        gross = empty + 1.6 + mass
        if phase == "arming":
            shape = 0.55
        else:
            shape = max(
                0.5,
                1.0
                + 18.0 * (gross / 150.0) ** 1.5
                + 0.00045 * hypot(vx, vy) ** 3
                + gross * 9.81 * max(vz, 0.32 * vz) / 1000.0,
            )

        rows.append(
            dict(
                t_s=t,
                x_m=x,
                y_m=y,
                z_m=z,
                vx_ms=vx,
                vy_ms=vy,
                vz_ms=vz,
                phase=phase,
                power_kw=shape,
                payload_kg=mass,
                hook_x_m=hx,
                hook_y_m=hy,
                hook_z_m=hz,
                bundle_x_m=hx if attached else None,
                bundle_y_m=hy if attached else None,
                bundle_z_m=hz if attached else None,
                ground_z_m=ground,
            )
        )

    areas = [(b["t_s"] - a["t_s"]) * (a["power_kw"] + b["power_kw"]) / 7.2 for a, b in zip(rows, rows[1:])]
    factor = energy / fsum(areas)
    consumed = 0.0
    for i, r in enumerate(rows):
        if i:
            consumed += areas[i - 1] * factor
        r["power_kw"] *= factor
        r["energy_wh"] = consumed
        r["soc_pct"] = _soc_at_energy(consumed, energy, soc0, soc1, bat_params)
    rows[-1].update(energy_wh=energy, soc_pct=soc1)
    return rows
