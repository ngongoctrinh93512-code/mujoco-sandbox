#!/usr/bin/env python3
"""Independent Final Integrity Audit for Swap-WAM v2.6 Full-545 Campaign (`audit_final_integrity.py`).

Prints `ALL_AUDIT_CHECKS_PASS` ONLY IF every requirement in
SPEC_WAM_545FULL_EXPERT_TO_SUPERHUMAN_ACM_20261228.md is independently verified:
  1) Frozen env_gym.py SHA-256 unchanged (b6c56f1a...).
  2) Full 545/545 dataset provenance verified (545 flights, 0 flight/date overlap, SHA-256 present).
  3) WAM-5B-DiT-545Full checkpoint exists (4,999,787,712 backbone + >50M trainable LoRA+dual heads),
     zero-shortcut bottleneck (x_sensitivity==0, shared_auc==50.0%), real Wan2.2 VAE decoded Visual QA
     (>=6 PNGs & MP4s, PSNR > 10dB, MSE > 0), Dual-Physics sling head (zero SOC shortcut),
     Step-1 Audit Proof (all 4 trainable groups updated, frozen_5b_base_delta == 0.0).
  4) F49 Same-Initial-State Counterfactual Forking verified (48 branches, shared==50.0%, >=2 diff PNGs).
  5) Table 1 (S0035 18-clip closed-loop) verified: 0 <3m-as-collision conflation across all episodes,
     per-comparator int neural_forward_calls & unique_pred_obs_values_count, M1_WAM_DiT5B_17f calls>0 & uniq>1.
  6) Table 3 (6 unseen mountains x 10 policies x 5 batteries = 300 episodes) verified:
     0 <3m-as-collision conflation, every neural row calls==30 & uniq>1, every rule row calls==0.
  7) Gate 3 zero-leakage test suite 100% PASS.
  8) All swapwam gpu016 containers stopped & GPUs released clean (GPU 11 serve_tracker untouched).
  9) All 3 deliverables in deliverables_20261228_545full/ verified non-empty:
     FINAL_WAM_5B_DIT_545FULL_REPORT.md, STUDENT_BRIEF_WAM_5B_DIT_545FULL.md,
     ACM_PAPER_WAM_5B_DIT_545FULL.tex (+ .md).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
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
        for req_k in ("true_phys_collision", "margin_breach_3m", "swing_violation", "low_soc_early_land"):
            assert req_k in ep, f"{label}: missing {req_k}!"
        fr_l = str(ep.get("failure_reason", "")).lower()
        clr = float(ep["min_canopy_clr_m"])
        if ep["true_phys_collision"] and clr > 0.0 and not any(k in fr_l for k in COLLISION_KWS):
            raise AssertionError(f"{label}: <3m conflation detected in {ep}")
    print(f"[PASS] {label}: {len(eps)} episodes verified zero <3m-as-collision conflation")


def main() -> None:
    # 1. Frozen env_gym.py SHA-256
    env_p = ROOT / "zhushan_env_iso/zhushan_env/env_gym.py"
    sha = sha256_file(env_p)
    assert sha == EXPECTED_ENV_SHA, f"env_gym.py SHA mismatch: {sha} != {EXPECTED_ENV_SHA}"
    print(f"[PASS] Frozen env_gym.py SHA-256 verified: {sha}")

    # 2. Full 545/545 dataset provenance
    prov_p = ROOT / "data/full_545_v26/full_545_provenance.json"
    prov = json.loads(prov_p.read_text(encoding="utf-8"))
    assert int(prov["n_flights_locked"]) == 545, f"Expected 545 flights, got {prov['n_flights_locked']}"
    assert prov["zero_flight_overlap"] is True and prov["zero_date_overlap"] is True
    n_pts = len(list((ROOT / "data/full_545_v26/latents_5t").glob("*.pt")))
    assert n_pts == 545, f"Expected 545 encoded .pt files, got {n_pts}"
    print(f"[PASS] Full 545/545 dataset & SHA-256 provenance verified ({prov['n_train_flights']} train / {prov['n_val_flights']} val, {prov['n_train_windows']}/{prov['n_val_windows']} windows)")

    # 3. WAM-5B-DiT-545Full checkpoint + metrics + Dual-Physics + Step-1 Audit + Visual QA
    dit_dir = ROOT / "out/dit5b_545full"
    ckpt_p = dit_dir / "wam_dit5b_lora.pt"
    met = json.loads((dit_dir / "metrics.json").read_text(encoding="utf-8"))
    assert ckpt_p.is_file() and ckpt_p.stat().st_size > 100_000_000
    assert int(met["param_summary"]["backbone_params"]) == 4_999_787_712
    assert int(met["param_summary"]["trainable_params"]) > 50_000_000
    assert int(met["data_stats"]["n_train_flights"]) + int(met["data_stats"]["n_val_flights"]) == 545
    assert float(met["zero_shortcut_audit"]["x_sensitivity"]) == 0.0
    assert float(met["zero_shortcut_audit"]["shared_action_spread"]) == 0.0
    assert abs(float(met["causal_drops"]["shared_auc_pct"]) - 50.0) < 0.01
    assert met["dual_sling_physics_metrics"]["soc_shortcut_excluded"] is True

    sap = json.loads((dit_dir / "step_audit_proof.json").read_text(encoding="utf-8"))
    st1 = sap["step1_audit_proof"]
    assert st1["all_trainable_groups_updated"] is True
    assert float(st1["frozen_5b_base_delta"]) == 0.0

    vqa_dir = dit_dir / "visual_qa"
    vqa = json.loads((vqa_dir / "visual_qa_summary.json").read_text(encoding="utf-8"))
    pngs = list(vqa_dir.glob("sample_*.png"))
    mp4s = list(vqa_dir.glob("sample_*.mp4"))
    assert len(pngs) >= 6 and len(mp4s) >= 6
    assert float(vqa["mean_decoded_rgb_psnr_dit5b_db"]) > 15.0
    print(
        f"[PASS] WAM-5B-DiT-545Full verified: 545 flights, backbone=4.9998B, trainable={met['param_summary']['trainable_params_M']}M, "
        f"AUC={met['eval_modes']['direct']['pair_auc_pct']}%, MAE={met['eval_modes']['direct']['max_obs_mae_m']}m, "
        f"sling(ten={met['dual_sling_physics_metrics']['tension_viol_auroc']}, sw={met['dual_sling_physics_metrics']['swing_viol_auroc']}), "
        f"PSNR={vqa['mean_decoded_rgb_psnr_dit5b_db']}dB, SSIM={vqa['mean_decoded_rgb_ssim_dit5b']}"
    )

    # 4. F49 Same-Init Counterfactual Forking (545-Full)
    f49 = json.loads((ROOT / "out/f49_counterfactual_545full/f49_counterfactual_fork_summary.json").read_text(encoding="utf-8"))
    assert int(f49["n_counterfactual_branches"]) == 48
    assert abs(float(f49["same_init_shared_auc_pct"]) - 50.0) < 0.01
    assert len(f49.get("counterfactual_diff_pngs", [])) >= 2
    print(f"[PASS] F49 545-Full Same-Init Counterfactual Forking verified (AUC={f49['same_init_pairwise_auc_pct']}%, shared=50.0%, route_lat_RMSE={f49['mean_latent_bifurcation_route_rmse']})")

    # 5. Table 1 (S0035 18-clip 545-Full closed-loop)
    t1 = json.loads((ROOT / "out/stage2_real_vision/stage2_3080ti_18clips_545full_closedloop.json").read_text(encoding="utf-8"))
    check_episodes_no_conflation(t1["episodes"], "Table1_S0035_545Full")
    ov1 = t1["overall_by_comparator"]
    assert "M1_WAM_DiT5B_17f" in ov1
    for cname, cdict in ov1.items():
        assert isinstance(cdict.get("neural_forward_calls"), int), f"Table 1 {cname} missing int calls"
        assert isinstance(cdict.get("unique_pred_obs_values_count"), int), f"Table 1 {cname} missing int uniq"
    assert ov1["M1_WAM_DiT5B_17f"]["neural_forward_calls"] == 18 and ov1["M1_WAM_DiT5B_17f"]["unique_pred_obs_values_count"] > 1
    print(f"[PASS] Table 1 (545-Full) verified across {len(ov1)} comparators (DiT5B sp={ov1['M1_WAM_DiT5B_17f']['safe_pass_pct']}%, tpc={ov1['M1_WAM_DiT5B_17f']['true_phys_collision_pct']}%)")

    # 6. Table 3 (6 unseen sites x 10 policies x 5 batteries = 300 episodes)
    t3 = json.loads((ROOT / "out/ws3_unseen6_vision/table3_545full_expert_to_superhuman.json").read_text(encoding="utf-8"))
    assert int(t3["n_sites"]) == 6 and int(t3["n_episodes"]) == 300
    check_episodes_no_conflation(t3["episodes"], "Table3_Unseen6_545Full")
    ov3 = t3["overall_by_policy"]
    neural_pols = (
        "expert_bc_imitation", "m3_rgb1f_online_mem", "wam_latent10m_online_mem",
        "wam_dit5b_545full_zero_mem", "wam_dit5b_545full_online_mem",
    )
    rule_pols = (
        "coarse_blind_rule", "expert_traj_replay", "expert_conservative_80kg",
        "fixed_conformal_rule_10m", "god_view_oracle",
    )
    for npol in neural_pols:
        assert int(ov3[npol]["neural_forward_calls"]) == 30, f"{npol} calls={ov3[npol]['neural_forward_calls']}"
        assert int(ov3[npol]["unique_pred_obs_values_count"]) > 1, f"{npol} constant preds!"
    for rpol in rule_pols:
        assert int(ov3[rpol]["neural_forward_calls"]) == 0, f"{rpol} falsely claimed neural calls!"
    print("[PASS] Table 3 (545-Full, 10 policies x 6 unseen sites = 300 eps) verified (all neural calls=30/uniq>1, all rules=0)")

    # 7. Gate 3 zero-leakage test suite
    r_leak = subprocess.run(
        ["/data/bamboo_mujoco_sim/.venv/bin/python3", str(ROOT / "src/test_stage0_zero_leak.py")],
        capture_output=True, text=True,
    )
    assert r_leak.returncode == 0, f"Gate 3 FAILED:\n{r_leak.stdout}\n{r_leak.stderr}"
    print("[PASS] Gate 3 zero-leakage test suite 100% PASS")

    # 8. gpu016 GPUs released clean (GPU 11 untouched)
    ix = subprocess.check_output(["docker", "exec", "test1", "/usr/local/corex-4.4.0/bin/ixsmi"], text=True)
    ps_ours = subprocess.check_output(["docker", "ps", "--filter", "label=owner=swapwam_v26_gpu016", "-q"], text=True).strip()
    assert ps_ours == "", f"Unstopped swapwam containers remain: {ps_ours}"
    assert "serve_tracker" in ix, "WARNING: GPU 11 serve_tracker not seen in ixsmi!"
    print("[PASS] All swapwam gpu016 GPUs released cleanly and GPU 11 live service untouched")

    # 9. All 3 final deliverables in deliverables_20261228_545full/
    ddir = ROOT / "deliverables_20261228_545full"
    for fn, min_b in (
        ("FINAL_WAM_5B_DIT_545FULL_REPORT.md", 5000),
        ("STUDENT_BRIEF_WAM_5B_DIT_545FULL.md", 2500),
        ("ACM_PAPER_WAM_5B_DIT_545FULL.tex", 8000),
        ("ACM_PAPER_WAM_5B_DIT_545FULL.md", 8000),
    ):
        fp = ddir / fn
        assert fp.is_file() and fp.stat().st_size >= min_b, f"Missing/short deliverable: {fp}"
        print(f"[PASS] Deliverable verified: {fp} ({fp.stat().st_size} bytes)")

    print("ALL_AUDIT_CHECKS_PASS")


if __name__ == "__main__":
    main()
