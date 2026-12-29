"""T100S A+B: paired synthetic terrain sensitivity using the B flight reference."""
import argparse
import csv
import json

import numpy as np
import coupled as a
from terrain import Terrace

REFERENCE = a.ROOT / "terrain_b" / "flight_reference"
OUTPUT = a.HERE / "local" / "ab"
PUBLISHED = a.HERE / "ab_results"
SEEDS = range(42, 47)


def profiles(folder=REFERENCE):
    """Use scene 01 to vary field levels only. Geometry stays hypothetical."""
    ref = json.loads((folder / "reference.json").read_text(encoding="utf8"))
    if (ref["schema_version"] != 1 or ref["units"] != "m"
            or ref["purpose"] != "reference_for_synthetic_scenes_only"):
        raise ValueError("Unexpected B reference schema or units")
    scene = ref["scenes"]["scene_001"]
    with (folder / "crossings.csv").open(encoding="utf-8-sig", newline="") as f:
        observed = [float(r["north_minus_south_m"]) for r in csv.DictReader(f)
                    if r["scene"] == "scene_001"]
    if scene["use"] != "sensitivity_reference_only" or len(observed) != scene["crossings"] or not observed:
        raise ValueError("Invalid scene 01 reference")
    levels = np.array([min(observed), np.median(observed), max(observed)])
    proposal = ref["proposed_scenarios"]
    recorded = [scene["reflector_delta_m"][k] for k in ("min", "median", "max")]
    if (proposal["flat_control_m"] != 0 or not np.all(np.isfinite(observed))
            or not np.allclose(levels, recorded)
            or not np.allclose(levels, proposal["assumed_plot_level_differences_m"])):
        raise ValueError("B observations and proposed levels disagree")

    def section(left, right, peak=.35, width=1.):
        return Terrace([-width/2, -.2, .2, width/2], [left, peak, peak, right])

    result = {"flat": section(0, 0, 0), "A": a.TERRAIN, "equal_fields": section(0, 0)}
    for d in levels:
        if not 0 < d < .35:
            raise ValueError("Plot levels must be below the assumed crest")
        tag = f"{d*100:g}cm"
        result["up_" + tag] = section(0, d)
        result["down_" + tag] = section(d, 0)
    median = levels[1]
    for peak in (.25, .50):
        if peak <= median:
            raise ValueError("Crest must be above the high plot")
        result[f"crest_{peak*100:g}cm"] = section(0, median, peak)
    for width in (.8, 1.2):
        result[f"width_{width*100:g}cm"] = section(0, median, width=width)
    return result


class FlightTrace:
    """Record candidate substeps once. All sections share the same flight.

    The current model has no terrain feedback before first contact. The cloud
    appends new parcels, preserves survivor order, and retires them at z=0.
    Therefore a nonnegative surface can be intersected offline by parcel ID.
    """
    def __init__(self, cloud, ceiling):
        self.cloud = cloud
        self.ceiling = ceiling
        self.ids = np.empty(0, dtype=int)
        self.count = 0
        self.segments = []

    def first_contact(self, start, end):
        new = len(start) - len(self.ids)
        if new < 0 or self.cloud.total_expired_kg:
            raise RuntimeError("Unexpected parcel removal before ground contact")
        if new:
            self.ids = np.concatenate((self.ids, np.arange(self.count, self.count + new)))
            self.count += new
        near = np.minimum(start[:, 2], end[:, 2]) <= self.ceiling
        if np.any(near):
            self.segments.append((self.ids[near], start[near], end[near], self.cloud.mass[near]))
        hit = end[:, 2] <= 0
        times = np.full(len(end), np.inf)
        times[hit] = start[hit, 2] / (start[hit, 2] - end[hit, 2])
        self.ids = self.ids[~hit]
        return times

    def finish(self):
        if self.cloud.total_expired_kg or len(self.ids) or not self.segments:
            raise RuntimeError("Incomplete flight trace")
        self.index, self.start, self.end, self.mass = map(np.concatenate, zip(*self.segments))
        self.segments.clear()

    def land(self, surface):
        if surface.z.min() < 0 or surface.z.max() > self.ceiling:
            raise ValueError("Surface outside recorded altitude range")
        times = surface.first_contact(self.start, self.end)
        hits = np.flatnonzero(np.isfinite(times))
        # Segments are chronological. Use only the earliest hit for each ID.
        ids, first = np.unique(self.index[hits], return_index=True)
        if not np.array_equal(ids, np.arange(self.count)):
            raise ArithmeticError("Missing first contact")
        k = hits[first]
        xy = self.start[k, :2] + times[k, None] * (self.end[k, :2] - self.start[k, :2])
        return xy, self.mass[k]


def fly(seed, batches, ceiling):
    sim = a.aircraft(seed)
    sim.cloud = cloud = a.ReplayCloud(sim.granule_cfg, batches, "vel")
    cloud.terrain = trace = FlightTrace(cloud, ceiling)
    for _ in range(65):
        a.step(sim)
    if cloud.index != len(batches) or cloud.n_airborne:
        raise ArithmeticError("DEM batches or flight incomplete")
    trace.finish()
    return trace


def measure(surface, xy, mass, *, unresolved_kg=0.0):
    total = mass.sum() + unresolved_kg
    if (not np.isfinite(xy).all() or not np.isfinite(mass).all()
            or not np.isfinite(unresolved_kg) or unresolved_kg < 0
            or np.any(mass <= 0) or abs(total - a.PAYLOAD) > 1e-8):
        raise ArithmeticError("Invalid landing or mass ledger")
    x = surface.offset(xy)
    lo, edge1, edge2, hi = surface.x
    mask = (lo <= x) & (x <= hi)
    zones = [x < lo, mask & (x < edge1), (edge1 <= x) & (x <= edge2),
             mask & (x > edge2), x > hi]
    shares = [float(100 * mass[z].sum() / total) for z in zones]
    if abs(sum(shares) + 100 * unresolved_kg / total - 100) > 1e-8:
        raise ArithmeticError("Non-exclusive landing zones")
    return dict(left_m=surface.z[0], right_m=surface.z[-1], crest_m=surface.z[1],
                width_m=hi-lo, parcels=len(mass), landed_kg=mass.sum(),
                left_field_pct=shares[0], approach_pct=shares[1], crest_pct=shares[2],
                departure_pct=shares[3], right_field_pct=shares[4],
                strip_pct=sum(shares[1:4]), fixed_1m_pct=100 * mass[abs(x) <= .5].sum()/total)


def simulate(seed, surfaces):
    batches = a.generate(seed, OUTPUT / f"seed_{seed}")
    trace = fly(seed, batches, max(s.z.max() for s in surfaces.values()))
    contacts = sum(r["contacts"] for _, r in batches)
    rows = []
    for name, surface in surfaces.items():
        metrics = measure(surface, *trace.land(surface))
        rows.append(dict(seed=seed, scenario=name, contact_pairs=contacts, **metrics))
    return rows


def summarize(rows):
    result = []
    for name in dict.fromkeys(r["scenario"] for r in rows):
        group = [r for r in rows if r["scenario"] == name]
        means = {k: np.mean([r[k] for r in group]) for k in group[0]
                 if k not in ("scenario", "seed", "contact_pairs")}
        means["parcels"] = int(means["parcels"])
        result.append(dict(scenario=name, seeds=len(group), **means))
    return result


def save(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.9f}" if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


def verify(rows, path):
    with path.open(encoding="utf8", newline="") as f:
        expected = list(csv.DictReader(f))
    if len(rows) != len(expected):
        raise ValueError(f"Unexpected row count for {path.name}")
    for row, baseline in zip(rows, expected):
        if set(row) != set(baseline) or row["scenario"] != baseline["scenario"]:
            raise ValueError(f"Unexpected schema or scenario for {path.name}")
        for k, v in row.items():
            if k != "scenario" and not np.isclose(v, float(baseline[k]), rtol=0, atol=1e-6):
                raise ValueError(f"{path.name} {row['scenario']} {k}: {v} != {baseline[k]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Run seed 42 only")
    mode.add_argument("--check", action="store_true", help="Compare all rows to the published run")
    args = parser.parse_args()
    surfaces = profiles()
    rows = []
    for seed in ([42] if args.smoke else SEEDS):
        rows.extend(simulate(seed, surfaces))
        print(f"seed {seed}: {len(surfaces)} profiles, mass conserved", flush=True)
    summary = summarize(rows)
    dest = OUTPUT / "smoke" if args.smoke else OUTPUT
    dest.mkdir(exist_ok=True, parents=True)
    for name, data in (("by_seed.csv", rows), ("summary.csv", summary)):
        save(dest / name, data)
        if args.check:
            verify(data, PUBLISHED / name)
    print("PASS", dest)


if __name__ == "__main__":
    main()
