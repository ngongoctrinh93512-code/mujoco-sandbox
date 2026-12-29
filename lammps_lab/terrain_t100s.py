"""T100S V3.3 · LAMMPS 联合版. An explicit --run starts the flight experiment."""
import argparse

import coupled as a
from terrain_ab import FlightTrace, SEEDS, measure, profiles, save, summarize
from t100s_rotor import DEFAULT_DIRECTION, MODEL_ID, T100SRotor


OUTPUT = a.HERE / "local" / MODEL_ID / "85mm"


def simulate(seed, surfaces, rotor):
    sim = a.aircraft(seed, rotor=rotor)
    cloud = sim.cloud
    cloud.terrain = trace = FlightTrace(cloud, max(s.z.max() for s in surfaces.values()))
    for _ in range(65):
        a.step(sim)
    if (sim.feed.remain_kg > 1e-9 or cloud.n_airborne
            or abs(cloud.total_emitted_kg + cloud.unresolved_kg - a.PAYLOAD) > 1e-8):
        raise ArithmeticError("Incomplete discharge or flight")
    trace.finish()
    rows = []
    for name, surface in surfaces.items():
        metrics = measure(surface, *trace.land(surface), unresolved_kg=cloud.unresolved_kg)
        rows.append(dict(seed=seed, scenario=name,
                         top_removed_kg=cloud.top_removed_kg, retained_kg=cloud.retained_kg,
                         nonexit_pct=100 * cloud.unresolved_kg / a.PAYLOAD,
                         **metrics))
    return rows, [dict(seed=seed, **record) for record in cloud.batches]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Start MuJoCo with archived DEM exits")
    parser.add_argument("--direction", choices=("ccw",), default=DEFAULT_DIRECTION,
                        help="Viewed from above (default: %(default)s)")
    parser.add_argument("--flat", action="store_true", help="Level ground only")
    parser.add_argument("--seed", type=int, choices=SEEDS, help="One seed instead of 42–46")
    args = parser.parse_args()
    if not args.run:
        parser.print_help()
        return
    rotor = T100SRotor(args.direction)
    surfaces = profiles()
    if args.flat:
        surfaces = {"flat": surfaces["flat"]}
    dest = OUTPUT / rotor.direction / ("flat" if args.flat else "ab")
    dest /= "all" if args.seed is None else f"seed_{args.seed}"
    rows, batches = [], []
    for seed in SEEDS if args.seed is None else [args.seed]:
        results, log = simulate(seed, surfaces, rotor)
        rows.extend(results)
        batches.extend(log)
    dest.mkdir(parents=True, exist_ok=True)
    save(dest / "batches.csv", batches)
    save(dest / "by_seed.csv", rows)
    save(dest / "summary.csv", summarize(rows))
    print(MODEL_ID, rotor.direction, dest)


if __name__ == "__main__":
    main()
