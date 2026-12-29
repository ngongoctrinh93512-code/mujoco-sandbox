#!/usr/bin/env python3
"""Step 5: Integrity & safety verification for /data/pilot_inversion_v26_gpu016/."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_ENV_SHA = "b6c56f1a5ce5234acc29b5e7bbd7f758a477178759ea45deb8767d4e1c50e4ab"
OUT_DIR = Path("/data/pilot_inversion_v26_gpu016/out")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    report = {}

    # 1. env_gym.py untouched check
    env_sha = sha256_file(Path("/data/bamboo_mujoco_sim/zhushan_env/env_gym.py"))
    assert env_sha == EXPECTED_ENV_SHA, f"env_gym.py SHA mismatch! {env_sha}"
    report["env_gym_sha256_ok"] = True
    report["env_gym_sha256"] = env_sha

    # 2. GPU 12 clean check + zero pilot_inversion containers
    ix = subprocess.check_output(
        ["bash", "-lc", "LD_LIBRARY_PATH=/usr/local/corex/lib64:/usr/local/corex/lib /usr/local/corex/bin/ixsmi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader"],
        text=True,
    )
    gpu_mem = {}
    for line in ix.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 2:
            gpu_mem[int(parts[0])] = int(parts[1].replace("MiB", "").strip())
    assert gpu_mem.get(12, 9999) < 100, f"GPU 12 memory not released: {gpu_mem.get(12)} MiB"
    dk = subprocess.check_output(
        ["docker", "ps", "--filter", "label=owner=pilot_inversion_v26", "--format", "{{.Names}}"],
        text=True,
    ).strip()
    assert dk == "", f"Leftover containers: {dk}"
    report["gpu12_mem_mib"] = gpu_mem.get(12)
    report["gpu11_mem_mib"] = gpu_mem.get(11)
    report["leftover_containers"] = 0

    # 3. Zero Split-A / Split-B leakage check
    cohort = pd.read_parquet(OUT_DIR / "t100s_pilot_cohort.parquet")
    a_rids = set(cohort.loc[cohort["split"] == "A", "rid"])
    b_rids = set(cohort.loc[cohort["split"] == "B", "rid"])
    assert len(a_rids & b_rids) == 0, "Split-A/B rid overlap!"
    for p, gp in cohort.groupby("owner_hash"):
        da = set(gp.loc[gp["split"] == "A", "work_date"].astype(str))
        db = set(gp.loc[gp["split"] == "B", "work_date"].astype(str))
        assert len(da & db) == 0, f"Date overlap for pilot {p}"
    # Verify aggregate buckets excluded
    assert "details" not in set(cohort["owner_hash"])
    assert "83dd99f865d5eae2" not in set(cohort["owner_hash"])
    report["cohort_zero_leak_ok"] = True
    report["cohort_pilots"] = int(cohort["owner_hash"].nunique())
    report["cohort_flights"] = int(len(cohort))

    # 4. BiGRU Split-B OOF & required artifacts check
    req_files = [
        "t100s_pilot_cohort.parquet",
        "micro_se3_full.csv",
        "seq_windows_2100.npz",
        "showcase_waveforms.json",
        "bigru_stick_inverter.pt",
        "bigru_splitB_scores.csv",
        "bigru_stick_metrics.json",
        "macro_irl_v51_metrics.json",
        "pilot_irl_params_30.csv",
        "pilot_table_30.csv",
        "final_summary_all.json",
    ]
    missing = [f for f in req_files if not (OUT_DIR / f).exists() or (OUT_DIR / f).stat().st_size == 0]
    assert not missing, f"Missing/empty output files: {missing}"
    bg = pd.read_csv(OUT_DIR / "bigru_splitB_scores.csv")
    assert set(bg["rid"]).issubset(b_rids), "BiGRU Split-B scores contain non-Split-B rids!"
    report["bigru_splitB_only_ok"] = True
    report["artifacts_count"] = len(req_files)

    # 5. Summary JSON sanity
    fin = json.loads((OUT_DIR / "final_summary_all.json").read_text())
    sh_e = fin["shapley_4factor"]["elite_top25_vs_ordinary_bot50"]
    s_sum = sum(sh_e["shapley_yuan_h"].values())
    assert abs(s_sum - sh_e["delta_yuan_h"]) < 0.08, f"Shapley additivity failed: {s_sum} vs {sh_e['delta_yuan_h']}"
    report["shapley_additivity_ok"] = True
    report["shapley_elite_delta_yuan_h"] = sh_e["delta_yuan_h"]
    report["shapley_sum_yuan_h"] = round(s_sum, 3)

    (OUT_DIR / "integrity_report.json").write_text(json.dumps(report, indent=2))
    print("INTEGRITY_ALL_PASS:", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
