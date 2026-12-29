#!/usr/bin/env python3
"""Aggregate Stage 2 3-seed x 1024-step results across M1/M2/M3/M4 (mean +/- std)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROOT = Path("/data/wam_v26_gpu016/out/stage2_full")
ARMS = ("M1_WAM_Full17f", "M3_RGB1f", "M4_BC_MFRL", "M2_NoVision")
SEEDS = (2601, 2602, 2603)

summary = {"seeds": list(SEEDS), "steps": 1024, "arms": {}}
for arm in ARMS:
    rows = []
    for s in SEEDS:
        p = ROOT / f"seed_{s}" / arm / "stage2_eval.json"
        if p.is_file():
            rows.append(json.loads(p.read_text(encoding="utf-8")))
    if not rows:
        continue
    def ms(vals):
        a = np.asarray(vals, dtype=float)
        return {"mean": round(float(a.mean()), 4), "std": round(float(a.std(ddof=0)), 4), "values": [round(float(v), 4) for v in a]}
    d = {
        "n_seeds": len(rows),
        "dataset": rows[0]["dataset"],
        "direct_concordance_auc": ms([r["direct"]["concordance_auc"] for r in rows]),
        "direct_hazard_auroc": ms([r["direct"]["hazard_auroc"] for r in rows]),
        "direct_max_obs_mae_m": ms([r["direct"]["max_obs_mae_m"] for r in rows]),
        "direct_max_obs_r2": ms([r["direct"]["max_obs_r2"] for r in rows]),
        "direct_obs_avoided_m": ms([r["direct"]["obs_avoided_m_vs_rand"] for r in rows]),
        "direct_eb_lcb": ms([r["direct"]["eb_lcb"]["lcb"] for r in rows]),
        "eb_lcb_all_passed": all(r["direct"]["eb_lcb"]["passed"] for r in rows),
        "conformal_q90_under_m": ms([r["conformal_cal"]["q90_under_m"] for r in rows]),
        "conformal_q85_under_m": ms([r["conformal_cal"]["q85_under_m"] for r in rows]),
    }
    if "shared" in rows[0]:
        d["shared_concordance_auc"] = ms([r["shared"]["concordance_auc"] for r in rows])
        d["zero_shortcut_x_sens"] = max(r["zero_shortcut_proof"]["x_sensitivity"] for r in rows)
    if "masked_vision" in rows[0]:
        d["masked_vision_auc"] = ms([r["masked_vision"]["concordance_auc"] for r in rows])
        d["masked_drop_pp"] = round((d["direct_concordance_auc"]["mean"] - d["masked_vision_auc"]["mean"]) * 100.0, 2)
    if "shuffled_vision_cross_scene" in rows[0]:
        d["cross_scene_swap_auc"] = ms([r["shuffled_vision_cross_scene"]["concordance_auc"] for r in rows])
        d["cross_scene_drop_pp"] = round((d["direct_concordance_auc"]["mean"] - d["cross_scene_swap_auc"]["mean"]) * 100.0, 2)
    summary["arms"][arm] = d

# Key deltas
m1 = summary["arms"].get("M1_WAM_Full17f", {})
m2 = summary["arms"].get("M2_NoVision", {})
m3 = summary["arms"].get("M3_RGB1f", {})
m4 = summary["arms"].get("M4_BC_MFRL", {})
summary["key_deltas_pp"] = {
    "M1_minus_M2_NoVision_pp": round((m1["direct_concordance_auc"]["mean"] - m2["direct_concordance_auc"]["mean"]) * 100.0, 2),
    "M1_minus_M3_RGB1f_pp": round((m1["direct_concordance_auc"]["mean"] - m3["direct_concordance_auc"]["mean"]) * 100.0, 2),
    "M1_minus_M4_BC_MFRL_pp": round((m1["direct_concordance_auc"]["mean"] - m4["direct_concordance_auc"]["mean"]) * 100.0, 2),
    "M1_masked_drop_pp": m1.get("masked_drop_pp"),
    "M1_cross_scene_swap_drop_pp": m1.get("cross_scene_drop_pp"),
}
(ROOT / "stage2_3seed_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print("STAGE2_3SEED_SUMMARY", json.dumps(summary, indent=2), flush=True)
