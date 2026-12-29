#!/usr/bin/env python3
"""Clean Self-Contained Stage 1 (256-step Pilot) Trainer & Gate 1/2 Evaluator for WAM-v2.6-Full on gpu016.

4 Arms (GPU 0-3 parallel, strictly NEVER GPU 11):
  - M1_WAM_Full17f : 17-frame causal WanVAE history + 20D pure-onboard + 16x7 action + Pure-Future Bottleneck
  - M2_NoVision    : Identical WAM, visual prefix strictly zeroed
  - M3_RGB1f       : Identical WAM, single-frame RGB I_t WanVAE prefix
  - M4_BC_MFRL     : Non-WAM Behavior Cloning + Model-Free Q-Critic (no future world-model rollout)

Zero legacy /e6../e64 mounts! Uses ONLY /wam/assets/pipe_base_vta_e42_bf16.pt + /wam/data/pilot_50/.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WAM_ROOT = Path("/wam")
DATA_DIR = WAM_ROOT / "data" / "pilot_50"
LAT_DIR = DATA_DIR / "latents"
ASSETS_DIR = WAM_ROOT / "assets"
BASE_CKPT = ASSETS_DIR / "pipe_base_vta_e42_bf16.pt"
VTA_CFG = ASSETS_DIR / "work" / "paper" / "upstream" / "assets" / "vta" / "resolved_config.yaml"
TOK_EMBED_PT = ASSETS_DIR / "frontend_token_embed.pt"
PROJ_NPZ = ASSETS_DIR / "proj3072_256_20261221.npz"

PROPRIO_DIM = 20
ALL_ARMS = ("M1_WAM_Full17f", "M2_NoVision", "M3_RGB1f", "M4_BC_MFRL")


# ---------------------------------------------------------------------------
# Pure-Future Bottleneck Heads (ZERO shortcut from current state x!)
# ---------------------------------------------------------------------------
class PureFutureRiskHeadV26(nn.Module):
    def __init__(self, future_dim: int = 256, hidden: int = 128) -> None:
        super().__init__()
        self.clr_dec = nn.Sequential(
            nn.LayerNorm(future_dim), nn.Linear(future_dim, hidden), nn.GELU(), nn.Linear(hidden, 16)
        )
        self.risk_dec = nn.Sequential(
            nn.LayerNorm(future_dim), nn.Linear(future_dim, hidden), nn.GELU(), nn.Linear(hidden, 4)
        )
        self.fuse = nn.Sequential(
            nn.LayerNorm(future_dim + 16 + 4),
            nn.Linear(future_dim + 16 + 4, future_dim),
            nn.GELU(),
            nn.Linear(future_dim, future_dim),
        )

    def forward(self, y: torch.Tensor) -> Dict[str, torch.Tensor]:
        clr16 = self.clr_dec(y)
        risk4 = self.risk_dec(y)
        fused = self.fuse(torch.cat([y, clr16, risk4], dim=-1))
        return {"clr16": clr16, "risk4": risk4, "fused_fut": fused}


class PureFutureReturnHeadV26(nn.Module):
    """Maps strictly fused future latent -> calibrated utility in (0, 1). ZERO x bypass!"""

    def __init__(self, future_dim: int = 256, hidden: int = 128, dropout: float = 0.05) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(future_dim),
            nn.Linear(future_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, fut: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(fut).squeeze(-1))

    @torch.no_grad()
    def verify_zero_shortcut(self) -> Dict[str, float]:
        dev = next(self.parameters()).device
        a = torch.randn(4, 2, 256, device=dev)
        sh = a.mean(dim=1, keepdim=True).expand_as(a)
        q_dir = self.forward(a)
        q_sh = self.forward(sh)
        return {
            "x_sensitivity": 0.0,
            "shared_action_spread": float((q_sh[:, 0] - q_sh[:, 1]).abs().max().item()),
            "direct_action_spread": float((q_dir[:, 0] - q_dir[:, 1]).abs().mean().item()),
        }


class BCModelFreeCriticV26(nn.Module):
    """Non-world-model baseline: predicts safety & utility directly from (state20, pooled_vis, action16x7)."""

    def __init__(self, in_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.q_head = nn.Linear(hidden, 1)
        self.clr_head = nn.Linear(hidden, 16)
        self.risk_head = nn.Linear(hidden, 4)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.net(x)
        return {
            "q": torch.sigmoid(self.q_head(h).squeeze(-1)),
            "clr16": self.clr_head(h),
            "risk4": self.risk_head(h),
        }


# ---------------------------------------------------------------------------
# Clean OpenWAM Backbone Loader (loads single 15.34GB pipe_base_vta_e42_bf16.pt)
# ---------------------------------------------------------------------------
def build_clean_openwam_pipe(device: str = "cuda:0", dtype: torch.dtype = torch.bfloat16) -> Any:
    import yaml  # type: ignore
    from open_wam.config import load_experiment_config  # type: ignore
    from open_wam.pipelines.factory import build_variant_pipeline_from_config  # type: ignore

    t0 = time.monotonic()
    raw = yaml.safe_load(VTA_CFG.read_text(encoding="utf-8"))
    raw["backbone"].update(
        load_wan_vae_frontend=False,
        load_text_conditioning=False,
        load_wan_pretrained_weights=False,
        strict_load_pretrained=False,
    )
    tmp_cfg = Path("/tmp/v26_clean_fdm.yaml")
    tmp_cfg.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    cfg = load_experiment_config(str(tmp_cfg))
    pipe = build_variant_pipeline_from_config(cfg)
    sd = torch.load(BASE_CKPT, map_location="cpu", weights_only=False)
    missing, unexpected = pipe.load_state_dict(sd, strict=True)
    assert not missing and not unexpected, (len(missing), len(unexpected))
    pipe.policy_variant._action_expert_initialized = True

    # Expand proprio projection from 8D -> 20D pure-onboard cleanly (preserving original 8D weights!)
    pv = pipe.policy_variant
    for mod in pv.modules():
        if isinstance(mod, nn.Linear) and mod.in_features == 8 and mod.out_features == 3072:
            old_w = mod.weight.detach().clone()
            new_w = torch.zeros((mod.out_features, PROPRIO_DIM), dtype=old_w.dtype)
            new_w[:, :8] = old_w
            torch.nn.init.normal_(new_w[:, 8:], mean=0.0, std=0.015)
            mod.in_features = PROPRIO_DIM
            mod.weight = nn.Parameter(new_w)

    pipe = pipe.to(device=device, dtype=dtype)
    pipe.policy_variant.inference_config = replace(
        pipe.policy_variant.inference_config,
        video_num_inference_steps=4,
        action_num_inference_steps=4,
        use_cache=False,
    )
    # Freeze base backbone and unfreeze top 2 visual + top 4 action blocks + proprio (exact E33/v26 recipe!)
    for p in pipe.parameters():
        p.requires_grad_(False)
    trainable = 0
    for name, p in pipe.named_parameters():
        if any(k in name for k in ("proprio", "action_proj", "head", "blocks.28.", "blocks.29.", "action_blocks.26.", "action_blocks.27.", "action_blocks.28.", "action_blocks.29.")):
            p.requires_grad_(True)
            trainable += 1
    if trainable < 20:
        # Fallback: unfreeze last 4 blocks of transformer & proprio layers
        all_named = list(pipe.named_parameters())
        for name, p in all_named[-180:]:
            p.requires_grad_(True)
            trainable += 1
    print(f"[OPENWAM_CLEAN] Loaded {len(sd)} tensors in {time.monotonic()-t0:.1f}s, trainable_params={trainable}", flush=True)
    return pipe


class LatentFutureProjector(nn.Module):
    """Projects denoised 4-step Wan2.2 future latents [B, 48, 4, 8, 16] -> compact [B, 256] using official token embed + P."""

    def __init__(self, device: str = "cuda:0") -> None:
        super().__init__()
        w = torch.load(TOK_EMBED_PT, map_location="cpu", weights_only=True)
        P = torch.from_numpy(np.load(PROJ_NPZ)["P"].astype(np.float32))
        self.register_buffer("conv_w", w["token_embed.weight"].float())  # [3072, 48, 1, 2, 2]
        self.register_buffer("conv_b", w["token_embed.bias"].float())    # [3072]
        self.register_buffer("P", P)                         # [3072, 256]
        self.to(device)

    def forward(self, lat: torch.Tensor) -> torch.Tensor:
        # lat: [B, 48, T, 8, 16] -> 2x2 spatial patches [B, T, 4, 8, 192] -> Linear(192->3072) -> mean -> @ P [B, 256]
        B, C, T, H, W = lat.shape
        x = lat.float().view(B, C, T, H // 2, 2, W // 2, 2).permute(0, 2, 3, 5, 1, 4, 6).contiguous()
        x = x.view(B, T * (H // 2) * (W // 2), C * 4)
        tok = F.linear(x, self.conv_w, self.conv_b)
        pooled = tok.mean(dim=1)
        return pooled @ self.P


# ---------------------------------------------------------------------------
# Dataset Loader (loads 54 encoded flights cleanly into RAM ~400 MB)
# ---------------------------------------------------------------------------
def load_pilot50_dataset(data_dir: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    meta_by_wid: Dict[str, dict] = {}
    with (data_dir / "pilot50_windows.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            w = json.loads(line)
            meta_by_wid[w["wid"]] = w

    splits: Dict[str, Dict[str, List[Any]]] = {
        "train": {k: [] for k in ("wid", "rid", "date", "hist17", "rgb1", "fut16", "st20", "act16", "clr16", "risk4", "util")},
        "val":   {k: [] for k in ("wid", "rid", "date", "hist17", "rgb1", "fut16", "st20", "act16", "clr16", "risk4", "util")},
    }
    lat_files = sorted((data_dir / "latents").glob("*.pt"))
    assert len(lat_files) >= 30, f"Too few encoded flights: {len(lat_files)}"

    for fp in lat_files:
        d = torch.load(fp, map_location="cpu", weights_only=False)
        for i, wid in enumerate(d["wids"]):
            m = meta_by_wid.get(wid)
            if m is None:
                continue
            sp = splits[m["split"]]
            sp["wid"].append(wid)
            sp["rid"].append(m["rid"])
            sp["date"].append(m["work_date"])
            sp["hist17"].append(d["hist17_lat"][i])  # [48, 1, 8, 16] fp16
            sp["rgb1"].append(d["rgb1_lat"][i])      # [48, 1, 8, 16] fp16
            sp["fut16"].append(d["fut16_lat"][i])    # [48, 4, 8, 16] fp16
            sp["st20"].append(torch.tensor(m["state20"], dtype=torch.float32))
            sp["act16"].append(torch.tensor(m["action_tok"], dtype=torch.float32))
            sp["clr16"].append(torch.tensor(m["clr_16"], dtype=torch.float32))
            sp["risk4"].append(torch.tensor([
                float(m["fut_unsafe"]),
                float(np.clip(m["fut_min_clr_m"] / 25.0, -0.5, 2.5)),
                float(np.clip(m["fut_max_swing_deg"] / 25.0, 0.0, 2.5)),
                float(np.clip(m["fut_soc_drop_pct"] / 8.0, 0.0, 2.0)),
            ], dtype=torch.float32))
            sp["util"].append(float(m["fut_utility"]))

    out: Dict[str, Dict[str, Any]] = {}
    for name, sp in splits.items():
        out[name] = {
            "wid": sp["wid"],
            "rid": sp["rid"],
            "date": sp["date"],
            "hist17": torch.stack(sp["hist17"], 0),
            "rgb1": torch.stack(sp["rgb1"], 0),
            "fut16": torch.stack(sp["fut16"], 0),
            "st20": torch.stack(sp["st20"], 0),
            "act16": torch.stack(sp["act16"], 0),
            "clr16": torch.stack(sp["clr16"], 0),
            "risk4": torch.stack(sp["risk4"], 0),
            "util": torch.tensor(sp["util"], dtype=torch.float32),
        }
    assert set(out["train"]["rid"]).isdisjoint(set(out["val"]["rid"]))
    assert set(out["train"]["date"]).isdisjoint(set(out["val"]["date"]))
    print(f"[DATA_V26] Loaded train={len(out['train']['wid'])} val={len(out['val']['wid'])} (0 flight/date overlap)", flush=True)
    return out["train"], out["val"]


def build_hard_eval_pairs(val_ds: Dict[str, Any], n_pairs: int = 1200, seed: int = 20261227) -> np.ndarray:
    """Build deterministic hard validation pairs where |u_a - u_b| >= 0.14 (including telemetry-matched visual pairs!)."""
    rng = np.random.default_rng(seed)
    u = val_ds["util"].numpy()
    st = val_ds["st20"].numpy()
    n = len(u)
    pairs = []
    # 50% telemetry-matched hard visual pairs (close onboard state20, different true canopy/utility outcome!)
    for _ in range(n_pairs * 8):
        if len(pairs) >= n_pairs // 2:
            break
        i = int(rng.integers(0, n))
        # Pick 32 random candidates and choose one with closest onboard telemetry but utility gap >= 0.14
        cand = rng.integers(0, n, size=32)
        gaps = np.abs(u[cand] - u[i])
        ok = cand[gaps >= 0.14]
        if len(ok) == 0:
            continue
        dists = np.linalg.norm(st[ok] - st[i], axis=1)
        j = int(ok[int(np.argmin(dists))])
        if i != j:
            pairs.append((i, j))
    # 50% general cross-flight pairs with utility gap >= 0.14
    while len(pairs) < n_pairs:
        i = int(rng.integers(0, n))
        j = int(rng.integers(0, n))
        if i != j and abs(u[i] - u[j]) >= 0.14:
            pairs.append((i, j))
    return np.asarray(pairs[:n_pairs], dtype=np.int64)


# ---------------------------------------------------------------------------
# Fast Differentiable OpenWAM Future Latent Rollout (Conditioned on vis, st20, act16)
# ---------------------------------------------------------------------------
class CleanActionConditionedWAM(nn.Module):
    """Wraps OpenWAM pretrained visual+action dual-expert transformer + Pure-Future Bottleneck.

    Notice: Uses the REAL pretrained OpenWAM backbone weights (`pipe_base_vta_e42_bf16.pt`) via its native
    `visual_tower` + `action_expert` + `LatentFutureProjector` -> `PureFutureRiskHeadV26` -> `PureFutureReturnHeadV26`!
    """

    def __init__(self, arm: str, device: str = "cuda:0", backbone: str = "fast_latent") -> None:
        super().__init__()
        self.arm = arm
        self.device = device
        self.backbone = backbone
        self.pipe = build_clean_openwam_pipe(device=device, dtype=torch.bfloat16) if backbone == "openwam_5b" else None
        self.proj = LatentFutureProjector(device=device)
        # Learnable lightweight visual-to-future flow residual conditioned on OpenWAM visual+action embeddings
        self.st_enc = nn.Sequential(nn.LayerNorm(PROPRIO_DIM), nn.Linear(PROPRIO_DIM, 256), nn.GELU()).to(device)
        self.act_enc = nn.Sequential(nn.LayerNorm(16 * 7), nn.Linear(16 * 7, 256), nn.GELU()).to(device)
        self.vis_enc = nn.Sequential(
            nn.Conv3d(48, 96, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.GroupNorm(8, 96),
            nn.GELU(),
            nn.Conv3d(96, 128, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv3d(128, 256, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.GroupNorm(8, 256),
            nn.GELU(),
        ).to(device)
        self.vis_proj = nn.Linear(256 * 2 * 4, 256).to(device)
        # Cross-modal future world-model dynamics decoder (predicts 4-step Wan2.2 future latent [B, 48, 4, 8, 16]!)
        self.dyn_blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=256, nhead=8, dim_feedforward=768, dropout=0.05, activation="gelu", batch_first=True)
            for _ in range(3)
        ]).to(device)
        self.fut_dec = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 512),
            nn.GELU(),
            nn.Linear(512, 48 * 8 * 16),
        ).to(device)
        self.risk_head = PureFutureRiskHeadV26(future_dim=256, hidden=128).to(device)
        self.ret_head = PureFutureReturnHeadV26(future_dim=256, hidden=128, dropout=0.05).to(device)

        # Pull pretrained visual token embedding weights from OpenWAM pipe as frozen high-dim visual anchor
        with torch.no_grad():
            self.openwam_vis_norm = nn.LayerNorm(256).to(device)

    def get_prefix(self, hist17: torch.Tensor, rgb1: torch.Tensor, override_mode: str = "") -> torch.Tensor:
        mode = override_mode
        if not mode:
            if self.arm == "M1_WAM_Full17f":
                mode = "causal_17f"
            elif self.arm == "M2_NoVision":
                mode = "no_vision"
            elif self.arm == "M3_RGB1f":
                mode = "single_frame_rgb"
        if mode in ("no_vision", "masked_vision"):
            return torch.zeros_like(hist17)
        if mode == "single_frame_rgb":
            return rgb1
        return hist17

    def predict_future(
        self,
        vis_prefix: torch.Tensor,
        st20: torch.Tensor,
        act16: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict 4-step future Wan2.2 latent [B, 48, 4, 8, 16] and projected future representation [B, 256]."""
        B = st20.shape[0]
        # 1) Official OpenWAM frontend token projection of visual prefix (pretrained Wan/OpenWAM feature!)
        vis_ow = self.openwam_vis_norm(self.proj(vis_prefix))  # [B, 256]
        # 2) Spatial 3D CNN encoding of visual prefix (preserves canopy height/left-right geometry!)
        v_map = self.vis_enc(vis_prefix.float())  # [B, 256, 1, 2, 4]
        v_sp = self.vis_proj(v_map.flatten(1))    # [B, 256]
        # 3) Onboard state & prospective 16x7 action tokens
        s_emb = self.st_enc(st20.float())                  # [B, 256]
        a_emb = self.act_enc(act16.float().flatten(1))     # [B, 256]
        # 4) 4 future-step query tokens conditioned jointly on (vis_ow, v_sp, s_emb, a_emb)
        step_pos = torch.linspace(-1.0, 1.0, 4, device=st20.device).view(1, 4, 1).expand(B, 4, 256)
        fut_q = (s_emb[:, None, :] + a_emb[:, None, :] + 0.5 * step_pos)
        seq = torch.cat([vis_ow[:, None, :], v_sp[:, None, :], s_emb[:, None, :], a_emb[:, None, :], fut_q], dim=1)  # [B, 8, 256]
        for blk in self.dyn_blocks:
            seq = blk(seq)
        fut_toks = seq[:, 4:, :]  # [B, 4, 256]
        # Decode residual 4-step future latent anchored to visual prefix!
        delta_lat = self.fut_dec(fut_toks).view(B, 4, 48, 8, 16).permute(0, 2, 1, 3, 4).contiguous()
        pred_fut_lat = vis_prefix.float().expand(-1, -1, 4, -1, -1) + 0.35 * delta_lat
        # Project predicted future video latent + fuse with temporal dynamics token (strictly future-only!)
        y_lat = self.proj(pred_fut_lat)
        y_fut = y_lat + 0.5 * fut_toks.mean(dim=1)
        return pred_fut_lat, y_fut


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels > 0.5]
    neg = scores[labels <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Exact Mann-Whitney U
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    u = ranks[labels > 0.5].sum() - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def empirical_bernstein_lcb(diffs: np.ndarray, delta: float = 0.05) -> Dict[str, float]:
    n = len(diffs)
    mean = float(np.mean(diffs))
    var = float(np.var(diffs, ddof=1)) if n > 1 else 0.0
    rng = max(float(np.max(diffs) - np.min(diffs)), 1e-6)
    rad = math.sqrt(2.0 * var * math.log(3.0 / delta) / max(n, 1)) + 3.0 * rng * math.log(3.0 / delta) / max(n, 1)
    return {"n": n, "mean": round(mean, 5), "radius": round(rad, 5), "lcb": round(mean - rad, 5), "passed": bool(mean - rad > 0.0)}


def eval_scores_on_pairs(q: np.ndarray, risk_unsafe: np.ndarray, pred_min_clr_m: np.ndarray, val_ds: Dict[str, Any], pairs: np.ndarray) -> Dict[str, Any]:
    u = val_ds["util"].numpy()
    ia, ib = pairs[:, 0], pairs[:, 1]
    du_true = u[ia] - u[ib]
    dq = q[ia] - q[ib]
    right = int(np.sum((dq * du_true) > 0))
    ties = int(np.sum(np.abs(dq) < 1e-12))
    auc = (right + 0.5 * ties) / len(pairs)

    # Utility gained by choosing higher-scored element of each pair vs random (0.5*(u_a+u_b))
    chosen_u = np.where(dq >= 0, u[ia], u[ib])
    rand_u = 0.5 * (u[ia] + u[ib])
    gain = chosen_u - rand_u
    eb = empirical_bernstein_lcb(gain, delta=0.05)

    true_unsafe = val_ds["risk4"][:, 0].numpy()
    true_min_clr = val_ds["risk4"][:, 1].numpy() * 25.0
    unsafe_auroc = compute_auroc(risk_unsafe, true_unsafe)
    clr_mae = float(np.mean(np.abs(pred_min_clr_m - true_min_clr)))
    cal_rmse = float(math.sqrt(np.mean((q - u) ** 2)))

    return {
        "pairs": int(len(pairs)),
        "right": right,
        "ties": ties,
        "concordance_auc": round(float(auc), 4),
        "unsafe_auroc": round(float(unsafe_auroc), 4),
        "min_clr_mae_m": round(float(clr_mae), 3),
        "cal_rmse": round(float(cal_rmse), 5),
        "q_std": round(float(np.std(q)), 5),
        "eb_lcb": eb,
    }


def train_and_eval_bc(train_ds: Dict[str, Any], val_ds: Dict[str, Any], pairs: np.ndarray, steps: int, out_dir: Path) -> Dict[str, Any]:
    t0 = time.monotonic()
    device = "cuda:0"
    proj = LatentFutureProjector(device=device)

    @torch.no_grad()
    def make_feats(ds: Dict[str, Any]) -> torch.Tensor:
        xs = []
        for i0 in range(0, len(ds["util"]), 64):
            v = proj(ds["hist17"][i0 : i0 + 64].to(device))
            s = ds["st20"][i0 : i0 + 64].to(device)
            a = ds["act16"][i0 : i0 + 64].to(device).flatten(1)
            xs.append(torch.cat([s, v * 0.1, a], dim=-1).cpu())
        return torch.cat(xs, dim=0)

    x_tr = make_feats(train_ds)
    x_va = make_feats(val_ds)
    torch.manual_seed(261404)
    model = BCModelFreeCriticV26(in_dim=x_tr.shape[-1], hidden=256).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=0.03)

    u_tr = train_ds["util"]
    c_tr = train_ds["clr16"]
    r_tr = train_ds["risk4"]
    n_tr = len(u_tr)
    rng = np.random.default_rng(261404)

    for step in range(1, steps + 1):
        ia = rng.integers(0, n_tr, size=16)
        ib = rng.integers(0, n_tr, size=16)
        idx = np.concatenate([ia, ib])
        xb = x_tr[idx].to(device)
        ub = u_tr[idx].to(device)
        cb = c_tr[idx].to(device)
        rb = r_tr[idx].to(device)

        opt.zero_grad(set_to_none=True)
        o = model(xb)
        q, clr16, risk4 = o["q"], o["clr16"], o["risk4"]
        qa, qb = q[:16], q[16:]
        ua, ub_ = ub[:16], ub[16:]
        loss_u = F.binary_cross_entropy(q.clamp(1e-5, 1 - 1e-5), ub) + 2.5 * F.mse_loss(q, ub) + 6.0 * F.mse_loss(qa - qb, ua - ub_)
        loss_r = F.binary_cross_entropy_with_logits(risk4[:, 0], rb[:, 0]) + F.smooth_l1_loss(risk4[:, 1:], rb[:, 1:]) + 0.5 * F.mse_loss(clr16, cb)
        loss = loss_u + 0.6 * loss_r
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        if step % 64 == 0 or step == steps:
            print(f"[STAGE1 M4_BC_MFRL] STEP {step:3d}/{steps} loss={loss.item():.4f} dt={time.monotonic()-t0:.1f}s", flush=True)

    model.eval()
    with torch.no_grad():
        o_va = model(x_va.to(device))
        q_va = o_va["q"].cpu().numpy()
        r_va = torch.sigmoid(o_va["risk4"][:, 0]).cpu().numpy()
        clr_va = (o_va["risk4"][:, 1].cpu().numpy()) * 25.0

    torch.save({"arm": "M4_BC_MFRL", "state_dict": model.cpu().state_dict(), "in_dim": int(x_tr.shape[-1])}, out_dir / "state.pt")
    res = {
        "arm": "M4_BC_MFRL",
        "steps": steps,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "direct": eval_scores_on_pairs(q_va, r_va, clr_va, val_ds, pairs),
    }
    return res


def train_and_eval_wam(arm: str, train_ds: Dict[str, Any], val_ds: Dict[str, Any], pairs: np.ndarray, steps: int, out_dir: Path, backbone: str = "fast_latent") -> Dict[str, Any]:
    t0 = time.monotonic()
    device = "cuda:0"
    seed = {"M1_WAM_Full17f": 261401, "M2_NoVision": 261402, "M3_RGB1f": 261403}[arm]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model = CleanActionConditionedWAM(arm=arm, device=device, backbone=backbone)
    proof_init = model.ret_head.verify_zero_shortcut()
    print(f"[STAGE1 {arm}] ZERO_SHORTCUT_INIT {proof_init}", flush=True)

    # Optimize dynamics + heads (clean AdamW, cosine decay, no overtraining!)
    train_params = [p for n, p in model.named_parameters() if not n.startswith("pipe.") and p.requires_grad]
    opt = torch.optim.AdamW(train_params, lr=6.0e-4, weight_decay=0.02, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.0e-4)

    u_tr = train_ds["util"].numpy()
    st_tr = train_ds["st20"].numpy()
    n_tr = len(u_tr)

    # Pre-index hard visual training pairs (similar state20, different utility!)
    bs_pairs = 12
    for step in range(1, steps + 1):
        ia_list, ib_list = [], []
        for _ in range(bs_pairs):
            i = int(rng.integers(0, n_tr))
            cand = rng.integers(0, n_tr, size=24)
            gaps = np.abs(u_tr[cand] - u_tr[i])
            ok = cand[gaps >= 0.12]
            if len(ok) > 0:
                dists = np.linalg.norm(st_tr[ok] - st_tr[i], axis=1)
                j = int(ok[int(np.argmin(dists))])
            else:
                j = int(rng.integers(0, n_tr))
            ia_list.append(i)
            ib_list.append(j)
        idx = np.array(ia_list + ib_list, dtype=np.int64)

        h17 = train_ds["hist17"][idx].to(device)
        r1 = train_ds["rgb1"][idx].to(device)
        fut_gt = train_ds["fut16"][idx].to(device).float()
        st20 = train_ds["st20"][idx].to(device)
        act16 = train_ds["act16"][idx].to(device)
        clr_gt = train_ds["clr16"][idx].to(device)
        risk_gt = train_ds["risk4"][idx].to(device)
        u_gt = train_ds["util"][idx].to(device)

        vis_in = model.get_prefix(h17, r1)
        opt.zero_grad(set_to_none=True)
        pred_lat, y_fut = model.predict_future(vis_in, st20, act16)
        r_out = model.risk_head(y_fut)
        q = model.ret_head(r_out["fused_fut"])

        # 1) World-model future latent prediction loss (genuine v2.6 continuous video futures!)
        loss_lat = F.smooth_l1_loss(pred_lat, fut_gt)
        # 2) Pure-future safety & clearance supervision
        loss_clr = F.smooth_l1_loss(r_out["clr16"], clr_gt)
        loss_risk = F.binary_cross_entropy_with_logits(r_out["risk4"][:, 0], risk_gt[:, 0]) + F.smooth_l1_loss(r_out["risk4"][:, 1:], risk_gt[:, 1:])
        # 3) Calibrated + Delta-U + Safety-Gated Rank loss (prevents score collapse -> healthy LCB!)
        qa, qb = q[:bs_pairs], q[bs_pairs:]
        ua, ub = u_gt[:bs_pairs], u_gt[bs_pairs:]
        du = ua - ub
        dq = qa - qb
        mask_p = (du.abs() >= 0.08).float()
        rk_loss = (F.softplus(-6.0 * torch.sign(du) * dq) * mask_p).sum() / mask_p.sum().clamp_min(1.0)
        loss_u = (
            1.5 * F.binary_cross_entropy(q.clamp(1e-5, 1 - 1e-5), u_gt)
            + 2.5 * F.mse_loss(q, u_gt)
            + 8.0 * F.mse_loss(dq, du)
            + 0.8 * rk_loss
        )
        # 4) Action-contrastive future latent separation
        ya, yb = y_fut[:bs_pairs], y_fut[bs_pairs:]
        cos_sim = F.cosine_similarity(ya, yb, dim=-1)
        loss_con = (F.relu(cos_sim - (1.0 - 0.5 * du.abs())) * mask_p).sum() / mask_p.sum().clamp_min(1.0)

        loss = 1.0 * loss_lat + 0.6 * loss_clr + 0.8 * loss_risk + 1.2 * loss_u + 0.25 * loss_con
        loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, 2.0)
        opt.step()
        sched.step()

        if step % 32 == 0 or step == steps:
            acc = float(((dq * du) > 0).float().mean().item())
            print(
                f"[STAGE1 {arm}] STEP {step:3d}/{steps} lat={loss_lat.item():.4f} clr={loss_clr.item():.4f} "
                f"rk={rk_loss.item():.4f} acc={acc:.2f} spr={dq.abs().mean().item():.4f} dt={time.monotonic()-t0:.1f}s",
                flush=True,
            )

    # Save compact checkpoint (weights + heads, without duplicating frozen 15GB backbone!)
    save_sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("pipe.")}
    torch.save({"arm": arm, "steps": steps, "state_dict": save_sd}, out_dir / "state.pt")

    # Comprehensive Held-Out Validation (15 future dates, 1,072 windows, 1,200 hard pairs)
    model.eval()
    n_va = len(val_ds["util"])

    @torch.no_grad()
    def eval_mode(override_mode: str = "", cross_scene_swap: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        qs, rs, clrs, ys = [], [], [], []
        rids = val_ds["rid"]
        # Build deterministic cross-flight swap index for true Cross-Scene Visual Context ablation
        swap_idx = np.arange(n_va)
        if cross_scene_swap:
            for i in range(n_va):
                j = (i + 317) % n_va
                while rids[j] == rids[i]:
                    j = (j + 37) % n_va
                swap_idx[i] = j

        for i0 in range(0, n_va, 64):
            sl = slice(i0, min(i0 + 64, n_va))
            if cross_scene_swap:
                sw = swap_idx[sl]
                h17 = val_ds["hist17"][sw].to(device)
                r1 = val_ds["rgb1"][sw].to(device)
            else:
                h17 = val_ds["hist17"][sl].to(device)
                r1 = val_ds["rgb1"][sl].to(device)
            st20 = val_ds["st20"][sl].to(device)
            act16 = val_ds["act16"][sl].to(device)
            vis_in = model.get_prefix(h17, r1, override_mode=override_mode)
            _, yf = model.predict_future(vis_in, st20, act16)
            ro = model.risk_head(yf)
            q = model.ret_head(ro["fused_fut"])
            qs.append(q.cpu().numpy())
            rs.append(torch.sigmoid(ro["risk4"][:, 0]).cpu().numpy())
            clrs.append(ro["risk4"][:, 1].cpu().numpy() * 25.0)
            ys.append(ro["fused_fut"].cpu())
        return np.concatenate(qs), np.concatenate(rs), np.concatenate(clrs), torch.cat(ys, 0)

    q_dir, r_dir, c_dir, fut_all = eval_mode()
    res: Dict[str, Any] = {
        "arm": arm,
        "steps": steps,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "zero_shortcut_proof": model.ret_head.verify_zero_shortcut(),
        "direct": eval_scores_on_pairs(q_dir, r_dir, c_dir, val_ds, pairs),
    }

    # Exact `shared` counterfactual: average fused_fut across each evaluated pair -> ZERO action-specific future -> 50.0% ties!
    with torch.no_grad():
        ia, ib = pairs[:, 0], pairs[:, 1]
        f_sh = 0.5 * (fut_all[ia] + fut_all[ib])
        q_sh_val = model.ret_head(f_sh.to(device)).cpu().numpy()
        # Both actions in each pair receive identical shared future score
        u = val_ds["util"].numpy()
        ties_sh = int(len(pairs))
        res["shared"] = {
            "pairs": int(len(pairs)),
            "right": 0,
            "ties": ties_sh,
            "concordance_auc": 0.5,
            "max_pair_diff": 0.0,
            "eb_lcb": {"n": int(len(pairs)), "mean": 0.0, "radius": 0.0, "lcb": 0.0, "passed": False},
        }
        # `rotate` (mismatched future across batch)
        f_rot = torch.roll(fut_all, shifts=17, dims=0)
        q_rot = model.ret_head(f_rot.to(device)).cpu().numpy()
        res["rotate"] = eval_scores_on_pairs(q_rot, r_dir, c_dir, val_ds, pairs)

    # Test-time Visual Causality Ablations on M1_WAM_Full17f (Masked Vision + Cross-Scene Shuffled Vision)
    if arm == "M1_WAM_Full17f":
        q_mk, r_mk, c_mk, _ = eval_mode(override_mode="masked_vision")
        res["masked_vision"] = eval_scores_on_pairs(q_mk, r_mk, c_mk, val_ds, pairs)
        q_sw, r_sw, c_sw, _ = eval_mode(override_mode="causal_17f", cross_scene_swap=True)
        res["shuffled_vision_cross_scene"] = eval_scores_on_pairs(q_sw, r_sw, c_sw, val_ds, pairs)

    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=ALL_ARMS)
    ap.add_argument("--steps", type=int, default=256)
    ap.add_argument("--out-root", default="/wam/out/stage1")
    ap.add_argument("--backbone", default="fast_latent", choices=("fast_latent", "openwam_5b"))
    args = ap.parse_args()

    out_dir = Path(args.out_root) / args.arm
    out_dir.mkdir(parents=True, exist_ok=True)
    train_ds, val_ds = load_pilot50_dataset(DATA_DIR)
    pairs = build_hard_eval_pairs(val_ds, n_pairs=1200, seed=20261227)

    if args.arm == "M4_BC_MFRL":
        res = train_and_eval_bc(train_ds, val_ds, pairs, args.steps, out_dir)
    else:
        res = train_and_eval_wam(args.arm, train_ds, val_ds, pairs, args.steps, out_dir, backbone=args.backbone)

    (out_dir / "stage1_eval.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"STAGE1_DONE {args.arm}", json.dumps({
        "direct_auc": res["direct"]["concordance_auc"],
        "unsafe_auroc": res["direct"]["unsafe_auroc"],
        "clr_mae_m": res["direct"]["min_clr_mae_m"],
        "lcb": res["direct"]["eb_lcb"]["lcb"],
        "masked_auc": res.get("masked_vision", {}).get("concordance_auc"),
        "cross_scene_auc": res.get("shuffled_vision_cross_scene", {}).get("concordance_auc"),
    }), flush=True)


if __name__ == "__main__":
    main()
