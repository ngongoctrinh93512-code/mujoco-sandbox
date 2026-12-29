"""Read precomputed rim crossings. No Numba or DEM process on the replay path."""
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from .geometry import BASE, CFG, rotor_kwargs

FLOWS = (0.2, 0.55, 1.0, 1.15)
PHASES = 6
N = 192
DURATION = 0.32
GRID = tuple((rpm, flow) for rpm in range(300, 1101, 100)
             for flow in FLOWS if (rpm, flow) != (1100, 0.2))
TABLES = Path(os.environ.get("T100S_TABLES", BASE / "lammps_tables"))
MANIFEST = json.loads((TABLES / "manifest.json").read_text(encoding="utf8"))
if (MANIFEST["solver"] != "LAMMPS" or MANIFEST["top_m"] != .085
        or "hertz/material" not in MANIFEST["pair"]
        or "tangential mindlin" not in MANIFEST["pair"] or MANIFEST["n"] != N
        or MANIFEST["phases"] != PHASES or MANIFEST["duration"] != DURATION
        or MANIFEST["dt"] != 2.e-6):
    raise ValueError("Expected V3.3 LAMMPS Hertz-Mindlin data")
MANIFEST["geometry_si"]["hood"] = tuple(MANIFEST["geometry_si"]["hood"])
SOURCE_KEY = hashlib.sha256(b"".join((BASE/p).read_bytes().replace(b"\r\n",b"\n")
    for p in ("geometry.json","inlet.py","lammps_disc.py","geometry.py"))).hexdigest()
if MANIFEST["source_sha256"] != SOURCE_KEY:
    raise ValueError("The LAMMPS model changed. Regenerate tables before replay.")


def filename(rpm, flow):
    return f"{rpm}_{flow:g}_on.npz"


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
    """Return signed rim data and separate retained and auger removal fractions."""
    if (abs(rpm), flow) not in GRID:
        raise ValueError("Unrecorded DEM condition")
    path = TABLES / filename(rpm, flow)
    if path.name not in MANIFEST["files"]:
        raise ValueError(f"No LAMMPS data for {rpm} rpm, {flow} kg/s. Rebuild the missing point.")
    if rotor_kwargs() != MANIFEST["geometry_si"]:
        raise ValueError("Rotor settings changed. Rebuild the DEM archive before replay.")
    if hashlib.sha256(path.read_bytes()).hexdigest() != MANIFEST["files"][path.name]["sha256"]:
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
        partition = list(pid[phase == i]) + row["top_ids"] + row["retained_ids"]
        if (row["phase"] != i or not row["engine"] or row["exited"] != exited
                or sorted(partition) != list(range(N)) or row["top_m"] != .085
                or row["retained"] != len(row["retained_ids"]) or row["early_contacts"] != 0
                or row["dt"] != 2e-6 or row["pair_force_particle_steps"] <= 0
                or row["vane_particle_steps"] <= 0 or row["wall_overlap_ratio"] >= .20):
            raise ValueError(f"Inconsistent DEM ledger {path.name} phase {i}")
    c, s = x / CFG["reference_radius_m"], y / CFG["reference_radius_m"]
    # Tangent is signed already. Do not mirror the CW samples a second time.
    values = np.column_stack((c * vx + s * vy, c * vy - s * vx, vz, z))
    values.setflags(write=False)
    retained = sum(s["retained"] for s in stats)
    removed = sum(len(s["top_ids"]) for s in stats)
    return values, retained/(PHASES*N), removed/(PHASES*N)
