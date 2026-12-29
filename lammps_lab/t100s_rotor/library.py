"""Read precomputed rim crossings. No Numba or DEM process on the replay path."""
from functools import lru_cache
import hashlib
import json
import math

import numpy as np

from .geometry import BASE, CFG, rotor_kwargs

FLOWS = (0.2, 0.55, 1.0)
PHASES = 6
N = 192
DURATION = 0.32
GRID = tuple((rpm, flow) for rpm in range(300, 1101, 100)
             for flow in FLOWS if (rpm, flow) != (1100, 0.2))
MANIFEST = json.loads((BASE / "samples" / "manifest.json").read_text(encoding="utf8"))
MANIFEST["geometry_si"]["hood"] = tuple(MANIFEST["geometry_si"]["hood"])


def filename(rpm, flow):
    return f"{rpm}_{flow:g}_110_1.npz"


def nearest(rpm, flow):
    """Select the closest flow first, then the closest available speed."""
    if not (math.isfinite(rpm) and math.isfinite(flow) and rpm > 0 and flow > 0):
        raise ValueError("Speed magnitude and flow must be finite and positive")
    key = min(GRID, key=lambda k: (abs(k[1] - flow), abs(k[0] - rpm)))
    maximum = 1000 if key[1] == 0.2 else 1100
    clipped = rpm < 300 or rpm > maximum or not FLOWS[0] <= flow <= FLOWS[-1]
    return key, clipped


@lru_cache(maxsize=52)
def load(rpm, flow):
    """Return [radial, tangent, up, height] per exit and the unresolved fraction."""
    if (abs(rpm), flow) not in GRID:
        raise ValueError("Unrecorded DEM condition")
    path = BASE / "samples" / filename(rpm, flow)
    if rotor_kwargs() != MANIFEST["geometry_si"]:
        raise ValueError("Rotor settings changed. Rebuild the DEM archive before replay.")
    if hashlib.sha256(path.read_bytes()).hexdigest() != MANIFEST["sha256"][path.name]:
        raise ValueError(f"DEM archive checksum mismatch {path.name}")
    with np.load(path, allow_pickle=False) as data:
        events = data["events"]
        stats = json.loads(str(data["stats"]))
    if (events.ndim != 2 or events.shape[1] != 9 or not len(events)
            or not np.isfinite(events).all() or len(stats) != PHASES):
        raise ValueError(f"Invalid DEM archive {path.name}")
    phase, pid, dwell, x, y, z, vx, vy, vz = events.T
    ids = phase * N + pid
    if (not np.array_equal(events[:, :2], np.floor(events[:, :2]))
            or phase.min() < 0 or phase.max() >= PHASES or pid.min() < 0 or pid.max() >= N
            or len(np.unique(ids)) != len(ids) or dwell.min() < 0 or dwell.max() > DURATION
            or not np.allclose(np.hypot(x, y), CFG["reference_radius_m"], rtol=0, atol=1e-9)):
        raise ValueError(f"Invalid rim crossing {path.name}")
    for i, row in enumerate(stats):
        exited = int(np.count_nonzero(phase == i))
        if (row["n"] != N or row["injected"] != N or row["exited"] != exited
                or row["retained"] != N - exited or row["duration"] != DURATION
                or row["dt"] != 2e-6 or row["particle_contacts"] <= 0
                or not math.isclose(row["nominal_pulse_s"] * flow, N * row["mass_kg"])):
            raise ValueError(f"Inconsistent DEM ledger {path.name} phase {i}")
    c, s = x / CFG["reference_radius_m"], y / CFG["reference_radius_m"]
    # Tangent is signed already. Do not mirror the CW samples a second time.
    values = np.column_stack((c * vx + s * vy, c * vy - s * vx, vz, z))
    values.setflags(write=False)
    return values, 1 - len(values) / (PHASES * N)
