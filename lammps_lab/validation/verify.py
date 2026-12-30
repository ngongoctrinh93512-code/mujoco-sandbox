"""Quick archive checks, no LAMMPS installation or private data required."""
import argparse
import csv
import json
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT/"results"


def check(test, message):
    if not test:
        raise ValueError(message)


def rows(name, n):
    with (ARCHIVE/name).open(encoding="utf-8-sig",newline="") as f:
        data=list(csv.DictReader(f))
    check(len(data)==n, name)
    return data


def near(x,y,eps=1e-8):
    check(isclose(float(x),float(y),abs_tol=eps,rel_tol=0), f"{x} vs {y}")


def check_tables():
    cases=rows("sweep.csv",16)
    check(len({r["case"] for r in cases})==16,"missing sweep case")
    check(sum(int(r["exits"]) for r in cases)==158984,"exit count")
    # Rounded values from the original experiments, independently of re-export.
    original=dict(base=11.851199,mu_0381=11.877754,mu_010=11.164009,mu_070=11.973202,
                  e_0323=12.097054,vane_035=11.910599,vane_0453=11.873711,roll=12.006251,
                  roll_soft=12.050969,mix=12.309047,mix_vane=12.287505,E_28=11.753106,
                  E_100=11.828894,mix_70=12.179341,e_0323_p3=12.029855,mix_p3=12.315619)
    for r in cases:
        near(r["mean_m_s"],original[r["case"]],.00000051)
    steps=rows("timestep.csv",3)
    for r,dt,avg in zip(steps,[2,1,.5],[11.851199,11.854924,11.827971]):
        near(r["dt_us"],dt)
        near(r["mean_m_s"],avg,.00000051)
    for r in steps+cases:
        check(int(r["injected"])==10084==sum(int(r[k]) for k in ("exits","top","retained")),r["case"])
    matched=rows("matched_long.csv",2)
    for r in cases+steps+matched:
        near(r["normal"],sum(float(r[k]) for k in ("first","repeat","sustained")))
        near(r["net"],sum(float(r[k]) for k in ("normal","friction_translation","friction_spin")))
    ledger=rows("energy/matched.csv",2)
    for r,other in zip(matched,ledger):
        check(r["exits"]==other["matched"]=="9646" and r["mode"]==other["mode"],"matched cohort")
        near(r["net"],other["vane_long_J_kg"])
        near(r["mean_m_s"],other["mean_m_s"])
        near(other["total_KE_J_kg"],1.125+sum(float(other[k+"_J_kg"]) for k in
             ("gravity","pair","plate","vane","hub","fixed")))
    for r in rows("energy/pair.csv",24):
        check(0<=float(r["total_fraction"])<=1, "two-sphere energy")
    for r in rows("micro.csv",16)+rows("alignment.csv",108):
        near(r["k1"],sum(float(r[k]) for k in ("k0","pair","vane","gravity")))
        near(r["momentum_error_m_s"],0)
        if r["case"]=="head":
            near(r["e_head"],.5,.015)
        check(float(r["pair"])<=1e-9,"pair energy")
    profile=json.loads((ROOT/"t70p.json").read_text(encoding="utf8"))
    check(profile["target"].endswith("T70P") and profile["unverified"]["disc_outer_radius_mm"] is None,
          "keep measured radius separate from legacy tests")
    print("PASS: 16 cases, 3 steps, 9646 paired IDs, 24 free impacts, 16 isolated and 108 timing trials")


def compare(local, archive):
    with local.open(encoding="utf-8-sig",newline="") as f:
        a=list(csv.reader(f))
    with archive.open(encoding="utf-8-sig",newline="") as f:
        b=list(csv.reader(f))
    check(len(a)==len(b),str(local))
    for i,(x,y) in enumerate(zip(a,b)):
        check(len(x)==len(y),f"{local}:{i}")
        for left,right in zip(x,y):
            if left!=right:
                near(left,right)
    print("PASS:",archive.relative_to(ARCHIVE))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--compare",action="store_true",help="check local reruns against all archived CSVs")
    args=parser.parse_args()
    check_tables()
    if args.compare:
        for path in sorted(ARCHIVE.rglob("*.csv")):
            subdir="summary" if path.parent.name=="energy" else ""
            compare(ROOT/"local"/subdir/path.name,path)
