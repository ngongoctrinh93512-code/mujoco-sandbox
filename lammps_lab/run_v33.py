"""Run the T100S V3.3 LAMMPS -> MuJoCo -> A+B experiments."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Run both field and single-bund simulations")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archived", action="store_true", help="Replay the packaged LAMMPS tables")
    source.add_argument("--force", action="store_true", help="Also recompute cached LAMMPS pulses")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not args.run:
        parser.print_help()
        return
    if args.workers < 1:
        parser.error("--workers must be positive")
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env.pop("T100S_TABLES", None)
    env["T100S_FORCE_REBUILD"] = "1" if args.force else "0"

    def run(*command):
        subprocess.run([sys.executable, *command], cwd=ROOT, env=env, check=True)

    workers = str(args.workers)
    if not args.archived:
        run("-m", "t100s_rotor.build_lammps", "--controls", "--workers", workers)
        env["T100S_TABLES"] = str(ROOT / "local" / "tables_85mm")
    run("terrain_t100s.py", "--run")
    run("field_v33.py", "--run", "--baseline", "--workers", workers)


if __name__ == "__main__":
    main()
