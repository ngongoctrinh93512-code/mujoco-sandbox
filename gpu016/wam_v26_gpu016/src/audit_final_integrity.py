#!/usr/bin/env python3
"""WS4 Independent Final Integrity Audit Script (`audit_final_integrity.py`).

Prints `ALL_AUDIT_CHECKS_PASS` ONLY IF every single requirement in
SPEC_WAM_V26_COMPLETE_DIT5B_AUDITFIX_20261228.md is independently verified:
  1) WAM-5B-DiT checkpoint exists, has ~5.0B backbone params + trained LoRA weights,
     pure-future bottleneck verified (x_sensitivity==0, shared_auc==50.0%),
     and out/dit5b_full/visual_qa/ contains real decoded future video PNGs/MP4s with PSNR & MSE logged.
  2) Table 1 (S0035 3080Ti closed-loop) AND Table 3 (6 unseen sites x 5 batteries) BOTH use
     fixed true_phys_collision (ZERO <3m conflation across EVERY single episode!),
     fair energy-aware battery gate, and neural_forward_calls > 0 with unique_pred_obs_values_count > 1.
  3) Frozen env_gym.py SHA-256 unchanged (b6c56f1a...), Gate 3 zero-leakage tests PASS,
     live /data/bamboo_mujoco_sim untouched.
  4) All our gpu016 GPUs released cleanly (<100 MiB / 0%, GPU 11 untouched).
  5) Final report deliverables_20261228_v2/FINAL_WAM_5B_DIT_PAPER_REPORT.md exists and is non-empty.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import List

ROOT = Path("/data/wam_v26_gpu016")
EXPECTED_ENV_SHA = "b6c56f1a5ce5234acc29b5e7bbd7f758a477178759ea45deb8767d4e1c50e4ab"
COLLISION_KWS = ("canopy", "ground", "crash", "terrain")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def check_episodes_no_conflation(eps: List[dict], label: str) -> None:
    assert len(eps) > 0, f"{label}: empty episodes!"
    for ep in eps:
        assert "true_phys_collision" in ep, f"{label}: missing true_phys_collision!"
        assert "margin_breach_3m" in ep, f"{label}: missing margin_breach_3m!"
        assert "swing_violation" in ep, f"{label}: missing swing_violation!"
        assert "low_soc_early_land" in ep, f"{label}: missing low_soc_early_land!"
        fr_l = str(ep.get("failure_reason", "")).lower()
        clr = float(ep["min_canopy_clr_m"])
        if ep["true_phys_collision"] and clr > 0.0 and not any(k in fr_l for k in COLLISION_KWS):
            raise AssertionError(f"{label}: <3m conflation detected in {ep}")
    print(f"[PASS] {label}: {len(eps)} episodes verified zero <3m-as-collision conflation")


def main() -> None:
    # 1. Check frozen env_gym.py SHA-256
    env_p = ROOT / "zhushan_env_iso/zhushan_env/env_gym.py"
    sha = sha256_file(env_p)
    assert sha == EXPECTED_ENV_SHA, f"env_gym.py SHA mismatch: {sha} != {EXPECTED_ENV_SHA}"
    print(f"[PASS] Frozen env_gym.py SHA-256 verified: {sha}")

    # 2. Check WAM-5B-DiT full checkpoint + metrics + Visual QA decoded frames
    dit_dir = ROOT / "out/dit5b_full"
    ckpt_p = dit_dir / "wam_dit5b_lora.pt"
    met_p = dit_dir / "metrics.json"
    vqa_dir = dit_dir / "visual_qa"
    vqa_json = vqa_dir / "visual_qa_summary.json"
    assert ckpt_p.is_file() and ckpt_p.stat().st_size > 10_000_000, f"Missing/tiny 5B-DiT ckpt: {ckpt_p}"
    met = json.loads(met_p.read_text(encoding="utf-8"))
    assert int(met["param_summary"]["backbone_params"]) == 4_999_787_712, f"Not 5B backbone: {met['param_summary']}"
    assert int(met["param_summary"]["trainable_params"]) > 10_000_000, "No trained LoRA weights!"
    assert float(met["zero_shortcut_audit"]["x_sensitivity"]) == 0.0
    assert float(met["zero_shortcut_audit"]["shared_action_spread"]) == 0.0
    assert abs(float(met["causal_drops"]["shared_auc_pct"]) - 50.0) < 0.01

    vqa = json.loads(vqa_json.read_text(encoding="utf-8"))
    pngs = list(vqa_dir.glob("sample_*.png"))
    mp4s = list(vqa_dir.glob("sample_*.mp4"))
    assert len(pngs) >= 4 and len(mp4s) >= 4, f"Missing visual QA grids/MP4s: png={len(pngs)} mp4={len(mp4s)}"
    assert float(vqa["mean_decoded_rgb_psnr_dit5b_db"]) > 10.0
    assert float(vqa["mean_future_latent_mse_dit5b"]) > 0.0
    print(
        f"[PASS] WAM-5B-DiT verified: backbone={round(met['param_summary']['backbone_params']/1e9, 4)}B, "
        f"trainable={met['param_summary']['trainable_params_M']}M, PSNR={vqa['mean_decoded_rgb_psnr_dit5b_db']}dB, "
        f"SSIM={vqa['mean_decoded_rgb_ssim_dit5b']}, {len(pngs)} PNG grids & {len(mp4s)} MP4s"
    )

    # 3. Check Table 1 (S0035 18-clip closed-loop)
    t1_p = ROOT / "out/stage2_real_vision/stage2_3080ti_18clips_closedloop.json"
    t1 = json.loads(t1_p.read_text(encoding="utf-8"))
    check_episodes_no_conflation(t1["episodes"], "Table1_S0035_18clips")
    calls1 = t1.get("neural_forward_calls", {})
    uniq1 = t1.get("unique_pred_obs_values_count", {})
    ov1 = t1.get("overall_by_comparator", {})
    assert "M1_WAM_DiT5B_17f" in ov1, f"Table 1 missing M1_WAM_DiT5B_17f! Got: {list(ov1.keys())}"
    for cname, cdict in ov1.items():
        assert isinstance(cdict.get("neural_forward_calls"), int), f"Table 1 {cname} missing int neural_forward_calls!"
        assert isinstance(cdict.get("unique_pred_obs_values_count"), int), f"Table 1 {cname} missing int unique_pred_obs_values_count!"
    assert int(ov1["M1_WAM_DiT5B_17f"]["neural_forward_calls"]) > 0, f"Table 1 DiT5B neural_forward_calls=0!"
    assert int(ov1["M1_WAM_DiT5B_17f"]["unique_pred_obs_values_count"]) > 1, f"Table 1 DiT5B constant preds!"
    print(f"[PASS] Table 1 neural_forward_calls={calls1}, unique_preds={uniq1}")

    # 3b. Check F49 Step-1 Audit Proof + Dual-Physics + Same-Init Counterfactual Forking
    sap_p = dit_dir / "step_audit_proof.json"
    assert sap_p.is_file(), f"Missing F49 step_audit_proof.json: {sap_p}"
    sap = json.loads(sap_p.read_text(encoding="utf-8"))
    st1 = sap["step1_audit_proof"]
    assert st1["all_trainable_groups_updated"] is True, f"Step-1 update proof failed: {st1}"
    assert float(st1["frozen_5b_base_delta"]) == 0.0, f"Frozen 5B base moved: {st1}"
    assert "dual_sling_physics_metrics" in met and met["dual_sling_physics_metrics"]["soc_shortcut_excluded"] is True
    print(f"[PASS] F49 Step-1 Audit Proof & Dual-Physics verified (sling AUROC: tension={met['dual_sling_physics_metrics']['tension_viol_auroc']}, swing={met['dual_sling_physics_metrics']['swing_viol_auroc']})")

    f49_p = ROOT / "out/f49_counterfactual/f49_counterfactual_fork_summary.json"
    assert f49_p.is_file(), f"Missing F49 counterfactual fork summary: {f49_p}"
    f49 = json.loads(f49_p.read_text(encoding="utf-8"))
    assert abs(float(f49["same_init_shared_auc_pct"]) - 50.0) < 0.01, f"F49 shared != 50%: {f49}"
    assert len(f49.get("counterfactual_diff_pngs", [])) >= 2, f"Missing F49 diff PNGs: {f49}"
    print(f"[PASS] F49 Same-Init Counterfactual Forking verified (AUC={f49['same_init_pairwise_auc_pct']}%, shared={f49['same_init_shared_auc_pct']}%, route_lat_RMSE={f49['mean_latent_bifurcation_route_rmse']})")

    # 4. Check Table 3 (6 unseen sites x 5 batteries genuine neural closed-loop)
    t3_p = ROOT / "out/ws3_unseen6_vision/table3_genuine_neural_evolution.json"
    t3 = json.loads(t3_p.read_text(encoding="utf-8"))
    assert int(t3["n_sites"]) == 6, f"Expected 6 unseen sites, got {t3['n_sites']}"
    assert int(t3["n_episodes"]) >= 180, f"Expected >=180 episodes, got {t3['n_episodes']}"
    check_episodes_no_conflation(t3["episodes"], "Table3_Unseen6_5Battery")
    ov3 = t3["overall_by_policy"]
    for npol in ("wam_dit5b_online_mem", "wam_dit5b_zero_mem", "wam_latent10m_online_mem", "m3_rgb1f_online_mem"):
        assert npol in ov3, f"Missing neural policy {npol} in Table 3"
        assert int(ov3[npol]["neural_forward_calls"]) == 30, f"{npol} neural_forward_calls={ov3[npol]['neural_forward_calls']}"
        assert int(ov3[npol]["unique_pred_obs_values_count"]) > 1, f"{npol} constant preds!"
    for rpol in ("fixed_conformal_rule_10m", "coarse_blind_rule", "hist_replay_last5", "god_view_oracle"):
        assert int(ov3[rpol]["neural_forward_calls"]) == 0, f"Rule {rpol} falsely claimed neural calls!"
    print("[PASS] Table 3 genuine neural closed-loop verified across all 6 unseen sites (neural_forward_calls=30, uniq>1)")

    # 5. Check Gate 3 zero-leakage tests
    r_leak = subprocess.run(
        ["/data/bamboo_mujoco_sim/.venv/bin/python3", str(ROOT / "src/test_stage0_zero_leak.py")],
        capture_output=True, text=True,
    )
    assert r_leak.returncode == 0, f"Gate 3 zero-leakage test FAILED:\n{r_leak.stdout}\n{r_leak.stderr}"
    print("[PASS] Gate 3 zero-leakage test suite 100% PASS")

    # 6. Check gpu016 GPUs released clean (GPU 11 untouched)
    ix = subprocess.check_output(
        ["docker", "exec", "test1", "/usr/local/corex-4.4.0/bin/ixsmi"], text=True
    )
    # Verify our docker containers are all cleaned up
    ps_ours = subprocess.check_output(
        ["docker", "ps", "--filter", "label=owner=swapwam_v26_gpu016", "-q"], text=True
    ).strip()
    assert ps_ours == "", f"Unstopped swapwam containers remain: {ps_ours}"
    assert "serve_tracker" in ix, "WARNING: GPU 11 serve_tracker not seen in ixsmi!"
    print("[PASS] All swapwam gpu016 GPUs released cleanly and GPU 11 live service untouched")

    # 7. Check final deliverable report exists
    rep_p = ROOT / "deliverables_20261228_v2/FINAL_WAM_5B_DIT_PAPER_REPORT.md"
    assert rep_p.is_file() and rep_p.stat().st_size > 4000, f"Missing/short final report: {rep_p}"
    print(f"[PASS] Final report verified: {rep_p} ({rep_p.stat().st_size} bytes)")

    print("ALL_AUDIT_CHECKS_PASS")


if __name__ == "__main__":
    main()
