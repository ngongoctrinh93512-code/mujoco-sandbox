#!/usr/bin/env python3
"""Stage 2 (Forecast + Visual Causality Interventions) & Stage 3 (deploy59 LCB Statistical Audit) for Swap-WAM v2.6.

Evaluates:
  - Standard interventions: pred320 (direct), shared320, rotate320, zero320
  - Test-time Visual Causality interventions (for C1_full17f, zero extra training cost!):
      * masked_vision320: zero out visual prefix latents at test time
      * shuffled_vision320: permute visual input at test time
  - BC & Model-Free RL evaluation on identical 36 held-out unseen-mountain panel
  - Exact `deploy59` Statistical Safety Audit (`LCB`, `mean`, `radius`, `passed`)
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import shutil
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from channels_v26 import ALL_ARMS, arm_vision_mode, instrument_pipe_20d
from wam_models_v26 import (
    BCModelFreePolicy,
    PureFutureReturnHead,
    PureFutureRiskHead,
    VisualModalityAdapter,
)

OUT = Path("/out")
DATA_DIR = Path("/v26data")
E58_OUT = Path("/e58/out")
SIX62_HIST_DIR = Path("/six62_hist")


def load_v26_ckpt(arm: str):
    ck_path = OUT / "runs" / arm / "state.pt"
    assert ck_path.is_file() and (OUT / "runs" / arm / "done").is_file(), f"{arm} checkpoint missing!"
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    ret_head = PureFutureReturnHead(**ck["ret_head_config"])
    ret_head.load_state_dict(ck["ret_head"])
    risk_head = PureFutureRiskHead(future_dim=256, hidden=128)
    risk_head.load_state_dict(ck["risk_head"])
    ret_head.eval()
    risk_head.eval()
    ret_head.verify_zero_shortcut()
    return ck_path, ck, ret_head, risk_head


@torch.no_grad()
def forecast_one_mode(
    pipe: Any,
    k: str,
    vision_mode: str,
    eval_aux: Dict[str, Any],
    bs: int = 6,
) -> Dict[str, Any]:
    from flow59 import D, bench, digest, node, segment, vta  # type: ignore

    c = node(k)
    q = D.load(E58_OUT / "inputs" / f"{k}.pt")
    assert q["sha"] == c["sha"]
    st = eval_aux["states20_eval"][k]
    z = vta(bench(k).parent)
    ind = z["ids"].index(k)
    t0_single = z["t0_latents"][ind : ind + 1]
    if vision_mode == "shuffled_vision":
        # Cross-Condition Vision Swap (scientifically clean, in-distribution visual causality test):
        # Replace k's 17-frame scene visual history with a genuine DIFFERENT-SCENE history latent (same action/proprio!)
        all_h_keys = sorted(p.stem for p in SIX62_HIST_DIR.glob("*.pt") if p.stem in eval_aux["states20_eval"])
        if len(all_h_keys) >= 2 and k in all_h_keys:
            k_pos = all_h_keys.index(k)
            k_swap = all_h_keys[(k_pos + 17) % len(all_h_keys)]
            if k_swap == k:
                k_swap = all_h_keys[(k_pos + 1) % len(all_h_keys)]
            h_obj = torch.load(SIX62_HIST_DIR / f"{k_swap}.pt", map_location="cpu", weights_only=False)
            t = h_obj["hist"][None].clone()
        else:
            h_obj = torch.load(SIX62_HIST_DIR / f"{k}.pt", map_location="cpu", weights_only=False)
            t = VisualModalityAdapter.transform_prefix_latent(t0_single, h_obj["hist"][None], mode="shuffled_vision", seed=269000 + ind)
    else:
        h_obj = torch.load(SIX62_HIST_DIR / f"{k}.pt", map_location="cpu", weights_only=False)
        assert h_obj["k"] == k and h_obj["sha"] == c["sha"], f"SHA mismatch on 17f history {k}"
        t_hist17 = h_obj["hist"][None]
        t = VisualModalityAdapter.transform_prefix_latent(t0_single, t_hist17, mode=vision_mode, seed=269000 + ind)
    key = digest(t[0])
    y, lat, elapsed = [], [], []
    for i in range(5):
        s0 = time.monotonic()
        f, u = segment(pipe, t, st[:, i], q["tokens"][:, 16 * i : 16 * (i + 1)], i, bs)
        t = f[:, :, -1:].contiguous()
        y.append(u)
        lat.append(f.view(6, 2, 48, 4, 8, 16).mean(1).half())
        elapsed.append(time.monotonic() - s0)
    return {
        "k": k,
        "vision_mode": vision_mode,
        "sha_input": key,
        "states": digest(st),
        "tokens": digest(q["tokens"]),
        "y": torch.stack(y),
        "lat": torch.stack(lat),
        "seconds": elapsed,
    }


@torch.no_grad()
def run_stage_forecast(arm: str) -> None:
    from flow59 import D, apply_trainable_state, base, build_fdm_e33, jobs  # type: ignore
    import model58 as M58  # type: ignore

    eval_aux_path = DATA_DIR / "v26_eval_aux.pt"
    if not eval_aux_path.is_file():
        eval_aux_path = Path("/e64out/e64_eval_aux.pt")
    eval_aux = torch.load(eval_aux_path, map_location="cpu", weights_only=False)

    # Evaluate BC & Model-Free RL directly on 54 panel inputs if arm == C4_bc_mfrl
    bc_scores = None
    bc_path = OUT / "runs" / arm / "bc_mfrl_state.pt"
    if bc_path.is_file():
        bc_ck = torch.load(bc_path, map_location="cpu", weights_only=False)
        bc_pol = BCModelFreePolicy(**bc_ck["config"])
        bc_pol.load_state_dict(bc_ck["state_dict"])
        bc_pol.eval()
        inp = D.load(Path("/e61/out/independent/inputs.pt"))
        assert inp["ids"] == M58.ids
        bc_scores = bc_pol.score(inp["x"].float()).double().numpy()

    ck_path, _, ret_head, risk_head = load_v26_ckpt(arm)
    base_vmode = arm_vision_mode(arm)
    # For C1_full17f, also run test-time Masked Vision & Shuffled Vision forecasts for Table 2!
    eval_modes = [base_vmode]
    if arm in ("C1_full17f", "C4_bc_mfrl"):
        eval_modes.extend(["masked_vision", "shuffled_vision"])

    torch.manual_seed(20261227)
    pipe, _, _ = build_fdm_e33(init_mode="vta_action", device="cuda:0", dtype=torch.bfloat16, eval_mode=True)
    base(pipe)
    pipe.policy_variant.inference_config = replace(
        pipe.policy_variant.inference_config,
        video_num_inference_steps=4,
        action_num_inference_steps=4,
        use_cache=False,
    )
    instrument_pipe_20d(pipe, arm, tracking=False)
    r = apply_trainable_state(pipe, str(ck_path))
    assert r["loaded"] == 179 and not r["missing"], r
    pipe.eval()

    for vm in eval_modes:
        dest = OUT / "forecast" / arm / vm
        dest.mkdir(parents=True, exist_ok=True)
        if len(list(dest.glob("*.pt"))) < 54:
            for idx, k in enumerate(jobs, 1):
                fp = dest / f"{k}.pt"
                if not fp.is_file():
                    v = forecast_one_mode(pipe, k, vm, eval_aux, bs=6)
                    D.save(v, fp)
                    if idx % 6 == 0 or idx == 54:
                        print(f"[FORECAST_V26 {arm}/{vm} {idx:2d}/54] {k} {sum(v['seconds']):.1f}s", flush=True)
        (dest / "done").touch()

    # Score Pure-Future Bottleneck + visual causality interventions
    out_scores: Dict[str, np.ndarray] = {}
    z_eval: Dict[str, np.ndarray] = {}

    fdir_base = OUT / "forecast" / arm / base_vmode
    p_base = torch.stack([D.load(fdir_base / f"{k}.pt")["y"] for k in M58.ids])
    assert p_base.shape == (54, 5, 6, 2, 256)

    for n in (5, 1):
        y = p_base[:, :n].mean(1)
        ft = risk_head(y)["fused_fut"]
        for tag, v in [
            ("pred", ft),
            ("shared", ft.mean(1, keepdim=True).expand_as(ft)),
            ("rotate", ft.roll(1, 1)),
            ("zero", torch.zeros_like(ft)),
        ]:
            a = ret_head(v).double().numpy()
            assert np.isfinite(a).all()
            if n == 5 and tag != "zero":
                out_scores[arm + ("" if tag == "pred" else "_" + tag)] = a
            z_eval[tag + str(n * 64)] = a[M58.X]

    # Test-time Masked Vision & Shuffled Vision scores (C1_full17f)
    for vm in eval_modes[1:]:
        fdir_vm = OUT / "forecast" / arm / vm
        p_vm = torch.stack([D.load(fdir_vm / f"{k}.pt")["y"] for k in M58.ids])
        y_vm = p_vm[:, :5].mean(1)
        ft_vm = risk_head(y_vm)["fused_fut"]
        a_vm = ret_head(ft_vm).double().numpy()
        out_scores[f"{arm}_{vm}"] = a_vm
        z_eval[f"{vm}320"] = a_vm[M58.X]

    if bc_scores is not None:
        out_scores[f"{arm}_bc_mfrl"] = bc_scores
        z_eval["bc_mfrl320"] = bc_scores[M58.X]

    (OUT / "independent").mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "independent" / f"raw_{arm}.npz", ids=M58.ids, **out_scores)

    # Evaluate pairwise ordering & calibration RMSE across 40m / 60m / 120m caps
    rows = list(csv.DictReader(open("/e54/out/report/branches.csv", encoding="utf-8-sig")))
    arr = lambda key: np.array([float(r[key]) for r in rows]).reshape(36, 6)
    hour, net, sec = arr("hour"), arr("net"), arr("sec")
    res: List[Dict[str, Any]] = []

    for cap in (40, 60, 120):
        msk = M58.rules(cap if cap in (40, 60) else 60)[0][M58.X]
        ok = msk & arr("ok" + str(cap if cap in (40, 60) else 60)).astype(bool)
        true_u = np.where(ok, np.clip(0.5 + (net - 62.288942631409974 * sec / 3600.0) / 110.0, 0.001, 0.999), 0.0)
        pairs = [
            (i, a, b)
            for i in range(36)
            for a, b in itertools.combinations(np.flatnonzero(ok[i]), 2)
            if abs(hour[i, a] - hour[i, b]) > 1e-9
        ]
        top = lambda y_: np.where(msk, y_, -np.inf).argmax(1)
        for tag, y_ in z_eval.items():
            ref = z_eval["pred320" if tag.endswith("320") else "pred64"]
            pick = top(y_)
            rt = sum((y_[i, a] - y_[i, b]) * (hour[i, a] - hour[i, b]) > 1e-12 for i, a, b in pairs)
            ties = sum(abs(float(y_[i, a] - y_[i, b])) <= 1e-12 for i, a, b in pairs)
            rev = sum((y_[i, a] - y_[i, b]) * (ref[i, a] - ref[i, b]) < -1e-12 for i, a, b in pairs)
            ix = np.arange(36)
            leg_mask = ok[ix, pick]
            # Strict ALL-IN-DENOMINATOR pph (unsafe/illegal choices contribute 0 net cargo, full time penalty!)
            chosen_pph_all = float(np.where(leg_mask, hour[ix, pick], 0.0).mean())
            chosen_pph_ok = float(hour[ix, pick][leg_mask].mean()) if leg_mask.any() else 0.0
            oracle_best = float(np.where(ok, hour, -np.inf).max(1)[ok.any(1)].mean())
            cal_rmse = float(np.sqrt(np.mean((y_[msk] - true_u[msk]) ** 2)))
            res.append({
                "arm": arm,
                "cap": cap,
                "setting": tag,
                "right": int(rt),
                "ties": int(ties),
                "pairs": len(pairs),
                "correct": round(float(rt / max(len(pairs), 1)), 4),
                "concordance_auc": round(float((rt + 0.5 * ties) / max(len(pairs), 1)), 4),
                "reversed_vs_pred": int(rev),
                "choice_change": int((pick != top(ref)).sum()),
                "choice_legal": int(leg_mask.sum()),
                "chosen_pph_all_denom": round(chosen_pph_all, 2),
                "chosen_legal_pph": round(chosen_pph_ok, 2),
                "oracle_best_pph": round(oracle_best, 2),
                "score_mae_vs_pred": round(float(np.abs(y_ - ref).mean()), 6),
                "cal_rmse_vs_true": round(cal_rmse, 5),
            })
            if tag in ("pred320", "shared320", "masked_vision320", "shuffled_vision320", "bc_mfrl320"):
                print(
                    f"[V26_ORDER {arm} cap={cap:3d}m {tag:18s}] {rt:3d}/{len(pairs):3d} ({100*rt/max(len(pairs),1):5.1f}%) "
                    f"legal={int(leg_mask.sum()):2d}/36 pph_all={chosen_pph_all:6.1f} calRMSE={cal_rmse:.4f}",
                    flush=True,
                )

    (OUT / "report").mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "report" / f"intervene_{arm}.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0].keys()))
        w.writeheader()
        w.writerows(res)
    (OUT / "report" / f"summary_{arm}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"EVAL_V26_OK {arm} -> {csv_path}", flush=True)


def run_stage_audit(arm: str) -> None:
    """Exact deploy59 statistical safety audit (LCB > 0 verification) across all evaluated tags."""
    import deploy59 as d  # type: ignore
    import model58 as m  # type: ignore

    base = OUT / "independent"
    e61_base = Path("/e61/out/independent")
    S = OUT / "policy" / arm
    S.mkdir(exist_ok=True, parents=True)
    m.S = d.S = m.R = d.R = S
    d.pred = S / "scores.npz"
    for name in ("inputs.pt", "selected.json"):
        shutil.copyfile(e61_base / name, S / name)

    ref = np.load("/e60/out/independent/scores.npz")
    data = np.load(base / f"raw_{arm}.npz")
    assert data["ids"].tolist() == m.ids == ref["ids"].tolist()

    tags = [k for k in data.files if k != "ids"] + ["direct"]
    d.cases = [("selected", tag) for tag in tags]
    np.savez(d.pred, **dict(data), direct=ref["direct"])
    d.freeze()
    d.audit()

    locked = m.load(S / "approved.json")
    pol = np.load(S / "policies.npz")
    bpol = np.load("/e60/out/independent/policies.npz")
    with open("/e54/out/report/branches.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    arr = lambda k: np.array([float(r[k]) for r in rows]).reshape(36, 6)
    net, sec = arr("net"), arr("sec")

    recs = []
    for cap in (40, 60):
        legal = m.rules(cap)[0][m.X] & arr("ok" + str(cap)).astype(bool)
        rate = lambda w, z: float(3600 * (net[z] * w[z]).sum() / (sec[z] * w[z]).sum()) if z.any() else None
        support = lambda w: ~((w > 0) & (~legal)).any(1)
        baseline = bpol[f"{cap}_selected_I"][m.X]
        for _, tag in d.cases:
            name = "selected_" + tag
            audit = next(r for r in locked["rows"] if r["cap"] == cap and r["name"] == name)
            p = pol[f"{cap}_{name}"][m.X]
            joint = support(p) & support(baseline)
            hr, ihr = rate(p, joint), rate(baseline, joint)
            row = {
                "cap": cap,
                "arm": arm,
                "tag": tag,
                "passed": audit["passed"],
                "why": audit["reason"],
                "lcb": round(float(audit["lcb"]), 6) if audit["lcb"] is not None else None,
                "mean": round(float(audit["mean"]), 6) if audit["mean"] is not None else None,
                "radius": round(float(audit["radius"]), 6) if audit["radius"] is not None else None,
                "variance": round(float(audit["variance"]), 8) if audit["variance"] is not None else None,
                "paired": int(joint.sum()),
                "hour": round(hr, 2) if hr else None,
                "I_hour": round(ihr, 2) if ihr else None,
                "vsI_changes": int((p.argmax(1) != baseline.argmax(1)).sum()),
            }
            recs.append(row)
            print(
                f"AUDIT_V26 {arm} cap={cap} {tag:22s} passed={row['passed']} "
                f"lcb={row['lcb']} mean={row['mean']} rad={row['radius']} hour={row['hour']}",
                flush=True,
            )
    m.write("decision.csv", recs)


def main() -> None:
    ap = argparse.ArgumentParser(description="Swap-WAM v2.6 Stage 2 Forecast & Stage 3 Audit")
    ap.add_argument("--arm", choices=ALL_ARMS, required=True)
    ap.add_argument("--stage", choices=("forecast", "audit", "both"), default="both")
    args = ap.parse_args()
    if args.stage in ("forecast", "both"):
        run_stage_forecast(args.arm)
    if args.stage in ("audit", "both"):
        run_stage_audit(args.arm)


if __name__ == "__main__":
    main()
