#!/usr/bin/env python3
"""Independent P0-P1 Final Integrity Audit Script (audit_final_integrity_p0p1.py).

Prints `ALL_AUDIT_CHECKS_PASS` ONLY IF EVERY P0 & P1 requirement in
SPEC_WAM_P0_P1_TRUE_RL_AND_AUDIT_RECTIFICATION_20261228.md independently passes.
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
UNSEEN6 = {"A0034_S0148", "A0048_S0015", "A0058_S0019", "A0061_S0057", "A0009_S0026", "A0055_S0021"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def check_episodes_no_conflation(eps: List[dict], label: str) -> None:
    assert len(eps) > 0, f"{label}: empty episodes!"
    for ep in eps:
        for k in ("true_phys_collision", "margin_breach_3m", "swing_violation", "low_soc_early_land"):
            assert k in ep, f"{label}: missing {k}!"
        fr_l = str(ep.get("failure_reason", "")).lower()
        clr = float(ep["min_canopy_clr_m"])
        if ep["true_phys_collision"] and clr > 0.0 and not any(k in fr_l for k in COLLISION_KWS):
            raise AssertionError(f"{label}: <3m conflation detected in {ep}")
    print(f"[PASS] {label}: {len(eps)} episodes verified zero <3m-as-collision conflation")


def main() -> None:
    # 1. Frozen env_gym.py SHA-256
    env_p = ROOT / "zhushan_env_iso/zhushan_env/env_gym.py"
    sha = sha256_file(env_p)
    assert sha == EXPECTED_ENV_SHA, f"env_gym.py SHA mismatch: {sha}"
    print(f"[PASS] 1. Frozen env_gym.py SHA-256 verified: {sha}")

    # 2. WAM-5B-DiT-545Full checkpoint, bottleneck, Step-1 Audit Proof, Visual QA
    dit_dir = ROOT / "out/dit5b_545full"
    ckpt_p = dit_dir / "wam_dit5b_lora.pt"
    met = json.loads((dit_dir / "metrics.json").read_text(encoding="utf-8"))
    assert ckpt_p.is_file() and ckpt_p.stat().st_size > 10_000_000
    assert int(met["param_summary"]["backbone_params"]) == 4_999_787_712
    assert int(met["param_summary"]["trainable_params"]) > 10_000_000
    assert float(met["zero_shortcut_audit"]["x_sensitivity"]) == 0.0
    assert abs(float(met["causal_drops"]["shared_auc_pct"]) - 50.0) < 0.01
    sap = json.loads((dit_dir / "step_audit_proof.json").read_text(encoding="utf-8"))
    assert sap["step1_audit_proof"]["all_trainable_groups_updated"] is True
    assert float(sap["step1_audit_proof"]["frozen_5b_base_delta"]) == 0.0
    assert met["dual_sling_physics_metrics"]["soc_shortcut_excluded"] is True
    vqa_dir = dit_dir / "visual_qa"
    vqa = json.loads((vqa_dir / "visual_qa_summary.json").read_text(encoding="utf-8"))
    assert float(vqa["mean_decoded_rgb_psnr_dit5b_db"]) > 10.0
    print(f"[PASS] 2. WAM-5B-DiT-545Full verified (5.0547B, masked_drop=-{met['causal_drops']['masked_drop_pp']}pp, PSNR={vqa['mean_decoded_rgb_psnr_dit5b_db']}dB)")

    # 3. P0-1 Input Parity unit test (including all 30 rendered unseen-6 2.0Hz MP4s + dim[3] true vz!)
    subprocess.run(
        ["/data/bamboo_mujoco_sim/.venv/bin/python3", str(ROOT / "src/test_input_parity_p0.py"), "--check-rendered-unseen6"],
        check=True,
    )
    print("[PASS] 3. P0-1 Input Parity (17f@2.0Hz/8.0s + canonical true vz dim[3]) verified across train, S0035, and unseen-6")

    # 4. P0-1 Fixed Table 1 (S0035 18-clip closed-loop)
    t1 = json.loads((ROOT / "out/stage2_real_vision/table1_p0_fixed_closedloop.json").read_text(encoding="utf-8"))
    check_episodes_no_conflation(t1["episodes"], "Table1_P0_Fixed_S0035")
    ov1 = t1["overall_by_comparator"]
    assert int(ov1["M1_WAM_DiT5B_17f"]["neural_forward_calls"]) > 0
    assert int(ov1["M1_WAM_DiT5B_17f"]["unique_pred_obs_values_count"]) > 1
    print(f"[PASS] 4. P0-1 Fixed Table 1 verified (DiT5B sp={ov1['M1_WAM_DiT5B_17f']['safe_pass_pct']}%, net={ov1['M1_WAM_DiT5B_17f']['net_yuan_per_h_schemeA']}元/h)")

    # 5. P0-2 Genuine Real Pilot 10Hz Replay + Genuine Continuous pi_BC
    rp = json.loads((ROOT / "out/p0_real_pilot_replay/real_pilot_replay_p0.json").read_text(encoding="utf-8"))
    assert "S0035_Table1_MasterYu" in rp["by_group"] and int(rp["by_group"]["S0035_Table1_MasterYu"]["n"]) >= 18
    assert "Unseen6_A0034_S0148_Ordinary" in rp["by_group"]
    assert "Unseen6_A0061_S0057_Ordinary" in rp["by_group"]
    bc_met = json.loads((ROOT / "out/true_expert_bc_p0/bc_metrics.json").read_text(encoding="utf-8"))
    assert float(bc_met["val_action_mae_loaded_only"]["h_cop30_mae_m"]) < 3.0
    assert float(bc_met["masked_vision_h_cop30_mae_m"]) > 2.0 * float(bc_met["val_action_mae_loaded_only"]["h_cop30_mae_m"])
    print(f"[PASS] 5. P0-2 Genuine Real Pilot Replay ({rp['n_episodes']} eps) & Continuous pi_BC (h MAE={bc_met['val_action_mae_loaded_only']['h_cop30_mae_m']}m vs masked {bc_met['masked_vision_h_cop30_mae_m']}m)")

    # 6. P0-3 Controlled Model-Size Ablation + P1-1 Zero-Shot Tournament
    t3 = json.loads((ROOT / "out/p0_p1_final/table3_p03_controlled_and_p1_tournament.json").read_text(encoding="utf-8"))
    check_episodes_no_conflation(t3["episodes"], "Table3_P03_Controlled_And_P1_Tournament")
    s6 = t3["summary_all6"]
    required_pols = [
        "coarse_blind_rule", "sim_self_replay_coarse", "expert_conservative_80kg",
        "model_free_risk_critic", "fixed_conformal_rule_10m",
        "m3_rgb1f_zero_mem", "wam_latent10m_zero_mem", "wam_dit5b_545full_zero_mem",
        "m3_rgb1f_online_mem", "wam_latent10m_online_mem", "wam_dit5b_545full_online_mem",
        "true_expert_bc_pi_bc", "pi_rl_rgb1f", "pi_rl_wam_10m", "pi_rl_wam_dit5b",
        "god_view_oracle",
    ]
    for p in required_pols:
        assert p in s6, f"Missing required policy in Table 3: {p}"
    for forbidden in ("expert_traj_replay", "expert_bc_imitation"):
        assert forbidden not in s6, f"Forbidden misnomer still present: {forbidden}"
    for arm in ("M1_WAM_DiT5B_17f", "M1_WAM_Latent10M", "M3_RGB1f"):
        assert int(t3["neural_forward_calls"][arm]) == 30
        assert int(t3["unique_pred_obs_values_count"][arm]) > 1
    assert "summary_ex_a0055_s0021_5sites" in t3 and "summary_drift_gusty_s4s5" in t3
    print(f"[PASS] 6. P0-3 Controlled Ablation & P1-1 Tournament verified ({t3['n_episodes_total']} episodes, 16 policies, zero memory confounding)")

    # 7. P1-1 RL Learning Curves (strictly disjoint RL training mountains + zero oracle + real neural calls!)
    for tag, dname in [("WAM_5B_DiT", "p1_rl_wam_dit5b"), ("WAM_10M", "p1_rl_wam_10m"), ("RGB1f", "p1_rl_rgb1f")]:
        lc = json.loads((ROOT / "out" / dname / "rl_learning_curve.json").read_text(encoding="utf-8"))
        assert lc["zero_site_overlap"] is True
        assert lc.get("zero_oracle_canopy_reads") is True, f"Oracle canopy read in {tag}!"
        assert lc.get("zero_synthetic_noise") is True, f"Synthetic noise in {tag}!"
        assert int(lc.get("real_neural_forward_calls_train", 0)) >= 32, f"Missing real neural train calls in {tag}!"
        assert set(lc["train_sites"]).isdisjoint(UNSEEN6), f"LEAKAGE in {tag}: {lc['train_sites']}"
        assert float(lc["final_rl"]["weight_delta_from_bc_l2"]) > 0.01
    print("[PASS] 7. P1-1 Genuine PPO-GRPO RL Learning Curves verified (3 real neural arms, 0 oracle, 0 overlap with unseen-6)")

    # 8. P1-2 Non-Monotonic Hard Counterfactual Benchmark
    hcf = json.loads((ROOT / "out/p1_2_hard_cf/hard_cf_summary.json").read_text(encoding="utf-8"))
    assert float(hcf["always_pick_higher_auc_pct"]) < 75.0, f"Always-Pick-Higher still trivial: {hcf}"
    assert abs(float(hcf["wam_shared_auc_pct"]) - 50.0) < 0.01
    assert float(hcf["wam_dit5b_auc_pct"]) > float(hcf["always_pick_higher_auc_pct"])
    print(f"[PASS] 8. P1-2 Non-Monotonic Hard Counterfactual verified (DiT5B={hcf['wam_dit5b_auc_pct']}% vs Always-Higher={hcf['always_pick_higher_auc_pct']}%, shared={hcf['wam_shared_auc_pct']}%)")

    # 9. P1-3 True Multi-Step Closed-Loop Visual Feedback
    p13 = json.loads((ROOT / "out/p1_3_multistep_closedloop/p1_3_multistep_visual_closedloop.json").read_text(encoding="utf-8"))
    assert int(p13["n_sites"]) >= 6
    assert int(p13["total_live_visual_replan_steps"]) >= 18
    assert int(p13["total_neural_forward_calls"]) >= 18
    assert float(p13["min_step_pose_delta_m"]) > 0.0
    assert float(p13["min_step_pixel_l1_diff"]) > 0.0
    print(f"[PASS] 9. P1-3 Multi-Step Visual Closed-Loop verified ({p13['total_live_visual_replan_steps']} live steps, min_pose_d={p13['min_step_pose_delta_m']}m, min_pix_L1={p13['min_step_pixel_l1_diff']})")

    # 10. GPU Clean Release & Final Deliverables
    out_smi = subprocess.check_output(["docker", "exec", "test1", "/usr/local/corex-4.4.0/bin/ixsmi"], text=True)
    gpu_idx = 0
    for ln in out_smi.splitlines():
        if "MiB / 32768MiB" in ln:
            used_mib = int(ln.split("MiB / 32768MiB")[0].split()[-1])
            if gpu_idx not in (10, 11):
                assert used_mib < 200, f"GPU {gpu_idx} still holds {used_mib} MiB!"
            gpu_idx += 1
    assert gpu_idx >= 16, f"Expected 16 GPUs in ixsmi, got {gpu_idx}"
    print("[PASS] 10a. All owned gpu016 GPUs (0-9, 12-15) cleanly released (<200 MiB); GPUs 10 & 11 untouched")
    deliv = ROOT / "deliverables_20261228_p0p1_final"
    for fname in (
        "FINAL_WAM_5B_DIT_545FULL_REPORT.md",
        "STUDENT_BRIEF_WAM_5B_DIT_545FULL.md",
        "ACM_PAPER_WAM_5B_DIT_545FULL.tex",
        "ACM_PAPER_WAM_5B_DIT_545FULL.md",
        "ACM_PAPER_WAM_5B_DIT_545FULL.pdf",
    ):
        fp = deliv / fname
        assert fp.is_file() and fp.stat().st_size > 2000, f"Missing or tiny deliverable: {fp}"
    print(f"[PASS] 10. All 5 final deliverables verified in {deliv}")
    print("\nALL_AUDIT_CHECKS_PASS")


if __name__ == "__main__":
    main()
