"""20D Pure-Onboard Proprioception Encoder Expansion for Swap-WAM v2.6 Coarse-30m-DEM Track.

Strictly zero god-view channels across ALL Coarse-30m-DEM arms (`C1_full17f`, `C2_novision`, `C3_rgb1f`, `C4_bc_mfrl`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

ALL_ARMS = ("C1_full17f", "C2_novision", "C3_rgb1f", "C4_bc_mfrl")
PROPRIO_DIM = 20


def arm_vision_mode(arm: str) -> str:
    if arm == "C1_full17f":
        return "causal_17f"
    if arm == "C2_novision":
        return "no_vision"
    if arm == "C3_rgb1f":
        return "single_frame_rgb"
    if arm == "C4_bc_mfrl":
        return "causal_17f"
    raise ValueError(f"Unknown v2.6 coarse-DEM arm: {arm}")


def expand_layer_to_20d(mod: nn.Linear, seed: int = 260001) -> None:
    """Orthogonal QR expansion from pretrained 8D proprioception to 20D pure-onboard sensors."""
    w = mod.weight.detach()
    h, n = w.shape
    if n in (20, 276):
        return
    assert n in (8, 264), f"Unexpected proprio linear input dim {n}"
    base8 = w[:, [1, 2, 4, 3, 4, 5, 6, 7]].cpu().double()
    base8[:, [2, 4]] *= 0.5
    ref_norm = base8.norm(dim=0, keepdim=True)
    med_norm = ref_norm.median(dim=1, keepdim=True).values.expand(1, 4)
    target_norms = torch.cat([ref_norm, med_norm], dim=1)

    draws = torch.randn(h, 12, generator=torch.Generator().manual_seed(seed + h), dtype=torch.float64)
    q = torch.linalg.qr(torch.cat([w[:, :8].cpu().double(), draws], dim=1), mode="reduced").Q[:, 8:]
    add = q * target_norms
    new = torch.cat([w[:, :8], add.to(w), w[:, 8:]], dim=1)
    mod.in_features = n + 12
    mod.weight = nn.Parameter(new, requires_grad=mod.weight.requires_grad)


def instrument_pipe_20d(pipe: Any, arm: str, tracking: bool = False) -> Optional[Dict[str, Any]]:
    enc = pipe.visual_tower.core.proprio_hidden_context_encoder
    assert enc is not None and enc.proj.in_features in (8, 20), f"Unexpected enc dim {enc.proj.in_features}"
    expand_layer_to_20d(enc.proj)
    enc.state_dim = enc.proj.in_features
    w = enc.proj.weight
    print("V26_COARSE_PROPRIO_20D", arm, tuple(w.shape), flush=True)
    if not tracking:
        return None
    n_cols = w.shape[1]
    report: Dict[str, Any] = {
        "arm": arm,
        "width": n_cols,
        "calls": 0,
        "backward": 0,
        "sample": w.detach().cpu().float().clone(),
        "gradient": torch.zeros(n_cols),
        "abs": torch.zeros(n_cols),
    }

    def fwd_hook(m: Any, inp: Any, out: Any) -> None:
        report["calls"] += 1
        assert inp[0].shape[-1] == n_cols, (inp[0].shape, n_cols)

    def bwd_hook(grad: torch.Tensor) -> None:
        report["backward"] += 1
        g = grad.detach().cpu().float()
        report["gradient"] += g.norm(dim=0)
        report["abs"] += g.abs().mean(dim=0)

    enc.proj.register_forward_hook(fwd_hook)
    w.register_hook(bwd_hook)
    return report


def save_channel_report(pipe: Any, report: Dict[str, Any], dest: Path) -> None:
    enc = pipe.visual_tower.core.proprio_hidden_context_encoder
    val = enc.proj.weight.detach().cpu().float()
    delta = (val - report["sample"]).norm(dim=0)
    torch.save(
        {
            "arm": report["arm"],
            "width": report["width"],
            "calls": report["calls"],
            "backward": report["backward"],
            "gradient": report["gradient"],
            "delta": delta,
            "abs": report["abs"],
        },
        dest / "channels_v26_report.pt",
    )
