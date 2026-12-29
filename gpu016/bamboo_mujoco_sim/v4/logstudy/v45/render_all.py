"""Materialize every held-out representative plan into gzipped per-frame files on node 16."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import csv
import json
from multiprocessing import Pool
from pathlib import Path

from simulate import export

_FOLD_PARAMS = {}
_PARAMS_V45 = {}


def _init_worker(fold_params, params_v45):
    global _FOLD_PARAMS, _PARAMS_V45
    _FOLD_PARAMS = fold_params
    _PARAMS_V45 = params_v45


def _resolve_params(md, cfg):
    model = cfg["model"]
    acct = md.get("account")
    if model in _FOLD_PARAMS and acct in _FOLD_PARAMS[model]:
        return _FOLD_PARAMS[model][acct]
    if model in _PARAMS_V45:
        return _PARAMS_V45[model]
    return None


def render(md):
    key = md["code"]
    cfg, summary, rows = json.loads(Path("plans", key + ".json").read_text(encoding="utf-8"))
    assert abs(sum(a["kg"] for a in rows) - float(md["target_kg"])) < 1e-5
    assert len(rows) == int(md["pred_laps"]) and rows[-1]["sortie"] == int(md["pred_sorties"])
    assert abs(sum(a["soc_start"] - a["soc_end"] for a in rows) - float(md["pred_pp"])) < 1e-4
    assert abs(sum(a["wh"] for a in rows) - float(summary["wh"])) < 1e-4
    assert abs(sum(a["seconds"] for a in rows) - float(md["pred_s"])) < 1e-4
    out = Path("heldout", key)
    p = _resolve_params(md, cfg)
    export(cfg, summary, rows, out, params=p)
    return key, json.loads((out / "summary.json").read_text(encoding="utf-8"))["frames"]


if __name__ == "__main__":
    with open("daily.csv", encoding="utf-8-sig", newline="") as f:
        tasks = list(csv.DictReader(f))
    assert len(tasks) == 1513
    fold_params = json.loads(Path("fold_params.json").read_text(encoding="utf-8")) if Path("fold_params.json").exists() else {}
    params_v45 = json.loads(Path("params_v45.json").read_text(encoding="utf-8")) if Path("params_v45.json").exists() else {}
    _init_worker(fold_params, params_v45)
    with Pool(24, initializer=_init_worker, initargs=(fold_params, params_v45)) as pool, open("frames.csv", "w", encoding="utf-8") as f:
        print("code,frames", file=f)
        for i, (k, n) in enumerate(pool.imap_unordered(render, tasks)):
            print(k, n, sep=",", file=f, flush=True)
            if i % 200 == 0:
                print(i + 1, flush=True)
    print("Done", len(tasks), flush=True)
