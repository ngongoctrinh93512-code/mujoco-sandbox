"""Read-only verification of archived speed and trajectory tables from lammps_lab."""
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .slow_audit import report as audit
from .speed_filter import report as speeds


def check_inlets():
    groups = []
    with ZipFile(audit.root / "runs.zip") as archive:
        assert archive.testzip() is None
        for material in (0, 1):
            samples = []
            for seed in (9775, 10076, 10377):
                key = f"{material}_{seed}"
                feed = np.loadtxt(BytesIO(archive.read(key + ".feed")))
                samples.append(feed[:, 1:3])
                for mode in ("on", "off"):
                    prefix = f"{key}_{mode}"
                    counts = archive.read(prefix + ".log").split()
                    injected, exited, retained = map(int, counts[:3])
                    assert injected == len(feed) == exited + retained
                    assert exited * 8 == len(archive.read(prefix + ".speed"))
            groups.append(np.vstack(samples))
    groups.append(np.vstack(groups))
    local = []
    for phase in range(3):
        with np.load(audit.root.parent / "runs" / f"v6_{phase}_2us_on.npz") as run:
            local.append(run["xyz"][:, :2])
    groups.append(np.vstack(local))
    table = pd.read_csv(audit.root / "inlet.csv").set_index("inlet")
    assert len(table) == len(groups)
    for name, xy in zip(("V6 urea", "V6 compound", "V6 both", "LAMMPS"), groups):
        left = xy[:, 0] < 0
        outer = np.linalg.norm(xy, axis=1) >= 0.045
        row = table.loc[name]
        assert row.n == len(xy) and row.negative_x == left.sum()
        np.testing.assert_allclose([row.negative_x_pct, row.outer_pct],
                                   [100 * left.mean(), 100 * outer.mean()], atol=1e-9, rtol=0)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable archive checks.")
    check_inlets()
    checked = {}

    def compare(folder, name, frame):
        # Round-trip intervals, blank cells and column types as in the CSV exports.
        actual = pd.read_csv(StringIO(frame.to_csv(index=False, float_format="%.17g")))
        expected = pd.read_csv(folder / name)
        # Sampled paths use float32. Libraries can promote the derived quantities differently.
        rtol = 3e-7 if name == "example.csv" else 1e-8
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False,
                                      check_exact=False, rtol=rtol, atol=1e-8, obj=name)
        checked[folder.name, name] = len(frame)

    def speed_table(name, rows):
        compare(speeds.root, name, pd.DataFrame(rows))

    def audit_table(frame, name):
        compare(audit.root, name, frame)

    with redirect_stdout(StringIO()):
        with patch.object(speeds, "save", speed_table):
            speeds.main()
        with patch.object(audit, "save", audit_table):
            audit.analyze()
    assert len(checked) == 9
    assert checked["speed_filter", "replicates.csv"] == 24 * 5
    assert checked["slow_audit", "cases.csv"] == 72
    assert checked["slow_audit", "slow.csv"] == 12567
    assert checked["slow_audit", "matched.csv"] == 12245
    print("PASS: archive CRC, inlet.csv, 9 regenerated tables, 24 runs x 5 cutoffs,"
          " 72 cases, 12567 slow exits, 12245 matched IDs")


if __name__ == "__main__":
    main()
