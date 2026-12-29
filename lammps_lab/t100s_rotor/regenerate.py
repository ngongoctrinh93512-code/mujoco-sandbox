"""Optional, explicit single-condition DEM rebuild. Never writes into the archive."""
import argparse
import json
import math
import numpy as np

from .geometry import BASE, SIGNS, DEFAULT_DIRECTION, rotor_kwargs
from .library import DURATION, GRID, N, PHASES, filename


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rpm", type=int, required=True)
    parser.add_argument("--flow", type=float, required=True)
    parser.add_argument("--direction", choices=SIGNS, default=DEFAULT_DIRECTION)
    args = parser.parse_args()
    if (args.rpm, args.flow) not in GRID:
        parser.error("Choose a speed and rate in the archived grid")
    from .rotor_dem import simulate

    rpm = SIGNS[args.direction] * args.rpm
    rows, stats = [], []
    for j in range(PHASES):
        result = simulate(**rotor_kwargs(), rpm=rpm, flow=args.flow,
                          particle_contact=True, n=N, phase=j * math.pi / PHASES,
                          seed=100 + j, duration=DURATION, trace_stride=0)
        events = result["events"].copy()
        if result["stats"]["injected"] != N or len(np.unique(events[:, 0])) != len(events):
            raise ArithmeticError("Incomplete pulse or duplicate crossing")
        events[:, 1] -= result["birth"][events[:, 0].astype(int)]
        rows.append(np.column_stack((np.full(len(events), j), events)))
        stats.append(result["stats"])
    dest = BASE.parent / "local" / "t100s_rebuilt" / filename(rpm, args.flow)
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dest, events=np.vstack(rows), stats=json.dumps(stats))
    print(dest)


if __name__ == "__main__":
    main()
