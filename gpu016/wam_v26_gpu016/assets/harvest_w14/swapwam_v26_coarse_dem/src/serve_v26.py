#!/usr/bin/env python3
"""Multi-Mode GPU Inference Server for Swap-WAM v2.6 Stage 4 Closed-Loop Evaluation.

Serves atomic IPC requests (`req/<id>.npz` -> `ans/<id>.json`) for:
  - `C1_full17f`: scores `direct`, `shared`, `masked_vision`, `shuffled_vision`
  - `C2_novision`: scores `no_vision`
  - `C3_rgb1f`: scores `single_frame_rgb`
  - `C4_bc_mfrl`: scores `bc_mfrl` (BC & Model-Free RL, no world-model rollout)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch

from action_space_v26 import action_to_tokens_16x7
from channels_v26 import ALL_ARMS, PROPRIO_DIM, arm_vision_mode, instrument_pipe_20d
from wam_models_v26 import (
    BCModelFreePolicy,
    PureFutureReturnHead,
    PureFutureRiskHead,
    VisualModalityAdapter,
)

OUT = Path("/out")


def put_json(path: Path, obj: Dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    os.replace(tmp, path)


def load_req(path: Path) -> Tuple[Dict[str, Any], torch.Tensor]:
    with np.load(path, allow_pickle=False) as a:
        ctx = json.loads(str(a["ctx"]))
        hist = torch.from_numpy(a["history"].copy())
    return ctx, hist


@torch.no_grad()
def serve_arm(arm: str, root: Path, wam_mode: bool = False, only_policy: str = "") -> None:
    assert arm in ALL_ARMS
    bs = int(os.environ.get("INFER_BS", "6"))

    # Special fast path for C4_bc_mfrl (no diffusion rollout needed!)
    if arm == "C4_bc_mfrl" and not wam_mode:
        import data51 as D51  # type: ignore
        from openwam_lib21 import OfficialWanVAE  # type: ignore

        bc_ck = torch.load(OUT / "runs" / arm / "bc_mfrl_state.pt", map_location="cpu", weights_only=False)
        bc_pol = BCModelFreePolicy(**bc_ck["config"]).cuda().eval()
        bc_pol.load_state_dict(bc_ck["state_dict"])
        vae = OfficialWanVAE(device="cuda:0", dtype=torch.bfloat16)
        W, b = D51.D.load_tok()
        stats = D51.D.load("/e44/out/heads_80.pt")["stats"]

        put_json(root / "ready.json", {"arm": arm, "mode": "bc_mfrl", "started": time.time()})
        done = {f.stem for f in (root / "ans").glob("*.json")}
        while not ((root / "cpu_done").exists() or (root / "cpu_failed").exists()):
            files = [f for f in (root / "req").glob("*.npz") if len(f.stem) == 64 and f.stem not in done]
            if not files:
                time.sleep(0.10)
                continue
            for f in sorted(files, key=lambda p: p.stat().st_mtime):
                st = time.monotonic()
                c, x_rgb = load_req(f)
                c.setdefault("root", str(c.get("ep_id", "global")))
                n = len(c["candidates"])
                h = torch.cat([vae.encode_singles(z.float() / 255.0).cpu().half() for z in x_rgb.split(4)])
                p = D51.D.feat(c)
                p["h_vis"] = D51.D.pool_frames(h.squeeze(2).transpose(0, 1).contiguous(), W, b).mean(0)
                v = D51.D.view({k: t[None] for k, t in p.items()}, stats)[0][0, :n].cuda().float()
                sc = bc_pol.score(v[None])[0].cpu().tolist()
                put_json(root / "ans" / f"{f.stem}.json", {"id": f.stem, "sha": c["sha"], "bc_mfrl": sc, "sec": time.monotonic() - st})
                done.add(f.stem)
        return

    # Full Swap-WAM server (C1_full17f, C2_novision, C3_rgb1f)
    import flow59 as F59  # type: ignore
    from openwam_lib21 import OfficialWanVAE  # type: ignore

    target = OUT / "runs" / arm / "state.pt"
    assert target.is_file() and target.with_name("done").is_file(), f"Missing trained checkpoint {target}"
    ck = torch.load(target, map_location="cpu", weights_only=False)
    ret_head = PureFutureReturnHead(**ck["ret_head_config"]).eval()
    ret_head.load_state_dict(ck["ret_head"])
    risk_head = PureFutureRiskHead(future_dim=256, hidden=128).eval()
    risk_head.load_state_dict(ck["risk_head"])
    ret_head.verify_zero_shortcut()

    torch.manual_seed(20261227)
    pipe, _, _ = F59.build_fdm_e33(init_mode="vta_action", device="cuda:0", dtype=torch.bfloat16, eval_mode=True)
    F59.base(pipe)
    pipe.policy_variant.inference_config = replace(
        pipe.policy_variant.inference_config,
        video_num_inference_steps=4,
        action_num_inference_steps=4,
        use_cache=False,
    )
    instrument_pipe_20d(pipe, arm, tracking=False)
    r = F59.apply_trainable_state(pipe, str(target))
    assert r["loaded"] == 179 and not r["missing"], r
    pipe.eval()

    gc.collect()
    torch.cuda.empty_cache()
    vae = OfficialWanVAE(device="cuda:0", dtype=torch.bfloat16)
    base_vmode = arm_vision_mode(arm)

    # Canonical action token normalization stats from OpenWAM
    import data42 as D42  # type: ignore
    rm, rs = D42.rm, D42.rs

    put_json(root / "ready.json", {"arm": arm, "vision_mode": base_vmode, "started": time.time()})
    print("V26_SERVING", arm, base_vmode, round(torch.cuda.memory_allocated() / 1e9, 2), "GB", flush=True)

    done = {f.stem for f in (root / "ans").glob("*.json")}
    t_start = time.monotonic()
    while not ((root / "cpu_done").exists() or (root / "cpu_failed").exists()):
        if time.monotonic() - t_start > 16 * 3600:
            raise TimeoutError("v26 serve queue timeout")
        files = [f for f in (root / "req").glob("*.npz") if len(f.stem) == 64 and f.stem not in done]
        if not files:
            time.sleep(0.10)
            continue
        for f in sorted(files, key=lambda p: p.stat().st_mtime):
            if (root / "cpu_failed").exists():
                return
            st = time.monotonic()
            c, x_rgb = load_req(f)
            n = len(c["candidates"])
            st20 = torch.tensor(c["state20"], dtype=torch.float32)[None].expand(n, -1).contiguous()
            assert st20.shape == (n, PROPRIO_DIM)

            toks_raw = torch.stack([torch.from_numpy(action_to_tokens_16x7(a)) for a in c["candidates"]], dim=0)
            cmd = ((toks_raw - rm) / rs).contiguous()

            # Encode prefix according to arm's visual modality
            def run_prefix_mode(vmode: str) -> torch.Tensor:
                if vmode in ("no_vision", "masked_vision"):
                    prefix = torch.zeros((1, 48, 1, 8, 16), dtype=torch.float16)
                elif vmode == "single_frame_rgb":
                    prefix = vae.encode_singles(x_rgb[-1:].float() / 255.0).cpu().half()
                else:
                    frames_mod = VisualModalityAdapter.transform_rgb_frames(x_rgb, vmode, seed=20261227)
                    prefix = vae.encode(frames_mod.float() / 255.0).cpu().half()[:, :, -1:].contiguous()
                _, y = F59.segment(pipe, prefix, st20, cmd, 0, bs=bs)
                return y

            out: Dict[str, Any] = {"id": f.stem, "sha": c["sha"], "arm": arm, "n": n}

            if arm == "C1_full17f" or (arm == "C4_bc_mfrl" and wam_mode):
                if only_policy in ("masked_vision", "shuffled_vision"):
                    y_ab = run_prefix_mode(only_policy)
                    ft_ab = risk_head(y_ab)["fused_fut"]
                    out[only_policy] = ret_head(ft_ab[None])[0].tolist()
                elif only_policy in ("direct", "shared"):
                    y_main = run_prefix_mode(base_vmode)
                    ft_main = risk_head(y_main)["fused_fut"]
                    out["direct"] = ret_head(ft_main[None])[0].tolist()
                    ft_sh = ft_main.mean(0, keepdim=True).expand_as(ft_main).contiguous()
                    out["shared"] = ret_head(ft_sh[None])[0].tolist()
                else:
                    y_main = run_prefix_mode(base_vmode)
                    ft_main = risk_head(y_main)["fused_fut"]
                    out["direct"] = ret_head(ft_main[None])[0].tolist()
                    ft_sh = ft_main.mean(0, keepdim=True).expand_as(ft_main).contiguous()
                    out["shared"] = ret_head(ft_sh[None])[0].tolist()
                    # Also score test-time Masked Vision & Shuffled Vision on exact same state!
                    for ab_mode in ("masked_vision", "shuffled_vision"):
                        y_ab = run_prefix_mode(ab_mode)
                        ft_ab = risk_head(y_ab)["fused_fut"]
                        out[ab_mode] = ret_head(ft_ab[None])[0].tolist()
            else:
                y_main = run_prefix_mode(base_vmode)
                ft_main = risk_head(y_main)["fused_fut"]
            if arm == "C2_novision":
                out["no_vision"] = ret_head(ft_main[None])[0].tolist()
            elif arm == "C3_rgb1f":
                out["single_frame_rgb"] = ret_head(ft_main[None])[0].tolist()

            out["sec"] = round(time.monotonic() - st, 3)
            put_json(root / "ans" / f"{f.stem}.json", out)
            done.add(f.stem)
            if len(done) <= 3 or len(done) % 15 == 0:
                print("V26_ANS", arm, len(done), c.get("ep_id"), n, out["sec"], flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Swap-WAM v2.6 Multi-Mode GPU Inference Server")
    ap.add_argument("--arm", choices=ALL_ARMS, required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--wam-mode", action="store_true", help="Serve 17f WAM state.pt on V4/C4 instead of BC fast path")
    ap.add_argument("--only-policy", default="", help="Optional single policy mode (direct/shared/masked_vision/shuffled_vision) for 3x faster sharding")
    args = ap.parse_args()
    root = Path(args.work_dir)
    try:
        serve_arm(args.arm, root, wam_mode=bool(args.wam_mode), only_policy=str(args.only_policy))
    except BaseException:
        (root / "gpu_failed").touch()
        raise


if __name__ == "__main__":
    main()
