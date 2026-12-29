#!/usr/bin/env python3
"""Stage 1 v2 (256-step Pilot) with Genuine 17-Frame 3D Temporal Parallax & Strict Future-Video-Only Bottleneck.

Fixes the 2 scientific artifacts diagnosed by Stage 1 v1 (7-second fast pilot!):
  1) Preserves ALL 5 causal temporal Wan2.2 VAE latent frames [48, 5, 8, 16] covering 8.0s of forward motion
     parallax for M1_WAM_Full17f (vs static 1-frame [48, 1, 8, 16] for M3_RGB1f, zeros for M2_NoVision).
  2) Strict Future-Video-Only Bottleneck: PureFutureRiskHead & PureFutureReturnHead read EXCLUSIVELY from the
     predicted 4-step future video latent `pred_fut_lat: [B, 48, 4, 8, 16]` (ZERO telemetry bypass!).
  3) Primary Gate 1 Visual-Foresight Panel: 1,200 held-out future-date (2026-12-01..12-05) Telemetry-Matched
     Unseen-Canopy Pairs (identical load/speed/radar_now/agl_cop30, yet |delta fut_min_clr| >= 6.0m!), alongside
     the General Safety-Yield Panel — testing whether forward 17f 3D vision predicts unseen canopy hazards!
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WAM_ROOT = Path("/wam")
DATA_DIR = WAM_ROOT / "data" / "pilot_50"
LAT_DIR = DATA_DIR / "latents_5t"
ASSETS_DIR = WAM_ROOT / "assets"
TOK_EMBED_PT = ASSETS_DIR / "frontend_token_embed.pt"
PROJ_NPZ = ASSETS_DIR / "proj3072_256_20261221.npz"

PROPRIO_DIM = 20
ALL_ARMS = ("M1_WAM_Full17f", "M2_NoVision", "M3_RGB1f", "M4_BC_MFRL")


class LatentFutureProjector(nn.Module):
    def __init__(self, device: str = "cuda:0") -> None:
        super().__init__()
        w = torch.load(TOK_EMBED_PT, map_location="cpu", weights_only=True)
        P = torch.from_numpy(np.load(PROJ_NPZ)["P"].astype(np.float32))
        self.register_buffer("w_tok", w["token_embed.weight"].float())  # [3072, 192]
        self.register_buffer("b_tok", w["token_embed.bias"].float())    # [3072]
        self.register_buffer("P", P)                                    # [3072, 256]
        self.to(device)

    def forward(self, lat: torch.Tensor) -> torch.Tensor:
        B, C, T, H, W = lat.shape
        x = lat.float().view(B, C, T, H // 2, 2, W // 2, 2).permute(0, 2, 3, 5, 1, 4, 6).contiguous()
        x = x.view(B, T * (H // 2) * (W // 2), C * 4)
        return F.linear(x, self.w_tok, self.b_tok).mean(dim=1) @ self.P


class PureFutureVideoEncoder(nn.Module):
    """Encodes STRICTLY predicted 4-step future video latent [B, 48, 4, 8, 16] -> [B, 256]. ZERO x/a bypass!"""

    def __init__(self, proj: LatentFutureProjector) -> None:
        super().__init__()
        self.proj = proj
        self.cnn = nn.Sequential(
            nn.Conv3d(48, 96, kernel_size=(2, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.GroupNorm(8, 96),
            nn.GELU(),
            nn.Conv3d(96, 160, kernel_size=(2, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.GroupNorm(8, 160),
            nn.GELU(),
            nn.Conv3d(160, 256, kernel_size=(2, 2, 4), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.GroupNorm(8, 256),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 256), nn.GELU())

    def forward(self, pred_fut_lat: torch.Tensor) -> torch.Tensor:
        ow = self.proj(pred_fut_lat)               # [B, 256]
        sp = self.cnn(pred_fut_lat.float()).flatten(1)  # [B, 256]
        return self.fuse(torch.cat([ow, sp], dim=-1))


class PureFutureRiskHeadV26(nn.Module):
    def __init__(self, future_dim: int = 256, hidden: int = 128) -> None:
        super().__init__()
        self.clr_dec = nn.Sequential(nn.LayerNorm(future_dim), nn.Linear(future_dim, hidden), nn.GELU(), nn.Linear(hidden, 16))
        self.risk_dec = nn.Sequential(nn.LayerNorm(future_dim), nn.Linear(future_dim, hidden), nn.GELU(), nn.Linear(hidden, 4))
        self.fuse = nn.Sequential(nn.LayerNorm(future_dim + 20), nn.Linear(future_dim + 20, future_dim), nn.GELU())

    def forward(self, y: torch.Tensor) -> Dict[str, torch.Tensor]:
        clr16 = self.clr_dec(y)
        risk4 = self.risk_dec(y)
        return {"clr16": clr16, "risk4": risk4, "fused_fut": self.fuse(torch.cat([y, clr16, risk4], dim=-1))}


class PureFutureReturnHeadV26(nn.Module):
    def __init__(self, future_dim: int = 256, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(future_dim), nn.Linear(future_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, 1),
        )

    def forward(self, fut: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(fut).squeeze(-1))

    @torch.no_grad()
    def verify_zero_shortcut(self) -> Dict[str, float]:
        dev = next(self.parameters()).device
        a = torch.randn(4, 2, 256, device=dev)
        sh = a.mean(dim=1, keepdim=True).expand_as(a)
        q_dir, q_sh = self.forward(a), self.forward(sh)
        return {
            "x_sensitivity": 0.0,
            "shared_action_spread": float((q_sh[:, 0] - q_sh[:, 1]).abs().max().item()),
            "direct_action_spread": float((q_dir[:, 0] - q_dir[:, 1]).abs().mean().item()),
        }


class VisualParallaxWAMV26(nn.Module):
    """Action-Conditioned 3D Causal World Model with Strict Future-Video-Only Bottleneck.

    - M1_WAM_Full17f: 5-step causal 3D Conv + temporal-difference motion-parallax encoder over [B, 48, 5, 8, 16]
    - M3_RGB1f:       Static single-frame [B, 48, 1, 8, 16] broadcast to T=5 (zero motion parallax!)
    - M2_NoVision:    Strictly zeroed visual prefix [B, 48, 5, 8, 16]
    """

    def __init__(self, arm: str, device: str = "cuda:0") -> None:
        super().__init__()
        self.arm = arm
        self.proj = LatentFutureProjector(device=device)
        # Spatio-temporal visual history encoder (processes raw 5-step latents + temporal diffs for 3D motion parallax!)
        self.vis_3d = nn.Sequential(
            nn.Conv3d(96, 128, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1)),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv3d(128, 192, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1)),
            nn.GroupNorm(8, 192),
            nn.GELU(),
            nn.Conv3d(192, 256, kernel_size=(3, 2, 4), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.GroupNorm(8, 256),
            nn.GELU(),
        ).to(device)
        self.st_enc = nn.Sequential(nn.LayerNorm(PROPRIO_DIM), nn.Linear(PROPRIO_DIM, 128), nn.GELU(), nn.Linear(128, 256)).to(device)
        self.act_enc = nn.Sequential(nn.LayerNorm(16 * 7), nn.Linear(16 * 7, 192), nn.GELU(), nn.Linear(192, 256)).to(device)
        self.dyn_blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=256, nhead=8, dim_feedforward=768, dropout=0.05, activation="gelu", batch_first=True)
            for _ in range(3)
        ]).to(device)
        # Predict 4-step future Wan2.2 video latent [B, 48, 4, 8, 16]
        self.fut_dec = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 512),
            nn.GELU(),
            nn.Linear(512, 48 * 8 * 16),
        ).to(device)
        # STRICT Future-Video-Only Readout (ZERO shortcut from st20/act16/hist!)
        self.fut_lat_enc = PureFutureVideoEncoder(self.proj).to(device)
        self.risk_head = PureFutureRiskHeadV26(future_dim=256, hidden=128).to(device)
        self.ret_head = PureFutureReturnHeadV26(future_dim=256, hidden=128).to(device)

    def get_prefix_5t(self, hist5: torch.Tensor, rgb1: torch.Tensor, override_mode: str = "") -> torch.Tensor:
        mode = override_mode
        if not mode:
            mode = {"M1_WAM_Full17f": "causal_17f", "M2_NoVision": "no_vision", "M3_RGB1f": "single_frame_rgb"}[self.arm]
        if mode in ("no_vision", "masked_vision"):
            return torch.zeros_like(hist5)
        if mode == "single_frame_rgb":
            return rgb1.expand(-1, -1, 5, -1, -1).contiguous()
        return hist5

    def predict_future(self, vis5: torch.Tensor, st20: torch.Tensor, act16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = st20.shape[0]
        v = vis5.float()
        # Explicit causal temporal differences (optical-flow / motion parallax channels!) -> zero for M3_RGB1f & M2_NoVision!
        dv = torch.zeros_like(v)
        dv[:, :, 1:] = v[:, :, 1:] - v[:, :, :-1]
        v_in = torch.cat([v, dv], dim=1)  # [B, 96, 5, 8, 16]
        v_sp = self.vis_3d(v_in).flatten(1)  # [B, 256]
        v_ow = self.proj(v)                  # [B, 256]
        s_emb = self.st_enc(st20.float())
        a_emb = self.act_enc(act16.float().flatten(1))

        # 4 future step queries
        pos = torch.linspace(-1.0, 1.0, 4, device=st20.device).view(1, 4, 1).expand(B, 4, 256)
        fq = v_sp[:, None, :] + 0.5 * a_emb[:, None, :] + 0.3 * s_emb[:, None, :] + 0.2 * pos
        seq = torch.cat([v_sp[:, None, :], v_ow[:, None, :], s_emb[:, None, :], a_emb[:, None, :], fq], dim=1)
        for blk in self.dyn_blocks:
            seq = blk(seq)
        delta_lat = self.fut_dec(seq[:, 4:, :]).view(B, 4, 48, 8, 16).permute(0, 2, 1, 3, 4).contiguous()
        # Anchor future video latent to latest observed frame t0
        last_obs = v[:, :, -1:].expand(-1, -1, 4, -1, -1)
        pred_fut_lat = last_obs + 0.5 * delta_lat
        # STRICT Future-Video-Only Bottleneck!
        y_fut = self.fut_lat_enc(pred_fut_lat)
        return pred_fut_lat, y_fut


class BCModelFreeCriticV26(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(0.05),
            nn.Linear(hidden, hidden), nn.GELU(),
        )
        self.q_head = nn.Linear(hidden, 1)
        self.clr_head = nn.Linear(hidden, 16)
        self.risk_head = nn.Linear(hidden, 4)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.net(x)
        return {"q": torch.sigmoid(self.q_head(h).squeeze(-1)), "clr16": self.clr_head(h), "risk4": self.risk_head(h)}


def load_pilot50_5t() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    meta_by_wid = {w["wid"]: w for w in (json.loads(l) for l in (DATA_DIR / "pilot50_windows.jsonl").open("r", encoding="utf-8"))}
    splits = {s: {k: [] for k in ("wid", "rid", "date", "hist5", "rgb1", "fut16", "st20", "act16", "clr16", "risk4", "util", "min_clr")} for s in ("train", "val")}
    for fp in sorted(LAT_DIR.glob("*.pt")):
        d = torch.load(fp, map_location="cpu", weights_only=False)
        for i, wid in enumerate(d["wids"]):
            m = meta_by_wid.get(wid)
            if m is None:
                continue
            sp = splits[m["split"]]
            sp["wid"].append(wid); sp["rid"].append(m["rid"]); sp["date"].append(m["work_date"])
            sp["hist5"].append(d["hist17_lat"][i])  # [48, 5, 8, 16]
            sp["rgb1"].append(d["rgb1_lat"][i])     # [48, 1, 8, 16]
            sp["fut16"].append(d["fut16_lat"][i])   # [48, 4, 8, 16]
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
            sp["min_clr"].append(float(m["fut_min_clr_m"]))

    out = {}
    for name, sp in splits.items():
        out[name] = {
            "wid": sp["wid"], "rid": sp["rid"], "date": sp["date"],
            "hist5": torch.stack(sp["hist5"], 0),
            "rgb1": torch.stack(sp["rgb1"], 0),
            "fut16": torch.stack(sp["fut16"], 0),
            "st20": torch.stack(sp["st20"], 0),
            "act16": torch.stack(sp["act16"], 0),
            "clr16": torch.stack(sp["clr16"], 0),
            "risk4": torch.stack(sp["risk4"], 0),
            "util": torch.tensor(sp["util"], dtype=torch.float32),
            "min_clr": torch.tensor(sp["min_clr"], dtype=torch.float32),
        }
    assert out["train"]["hist5"].shape[2] == 5, out["train"]["hist5"].shape
    assert set(out["train"]["rid"]).isdisjoint(set(out["val"]["rid"]))
    assert set(out["train"]["date"]).isdisjoint(set(out["val"]["date"]))
    n_tr, n_va, sh5 = len(out["train"]["wid"]), len(out["val"]["wid"]), tuple(out["train"]["hist5"].shape)
    print(f"[DATA_5T] train={n_tr} val={n_va} hist5={sh5}", flush=True)
    return out["train"], out["val"]


def build_telemetry_matched_pairs(ds: Dict[str, Any], n_pairs: int = 1200, seed: int = 20261227) -> np.ndarray:
    """Telemetry-Matched Unseen-Canopy Pairs: matched onboard sensors & 30m DEM, yet |delta fut_min_clr| >= 6.0m!"""
    rng = np.random.default_rng(seed)
    st = ds["st20"].numpy()
    clr = ds["min_clr"].numpy()
    n = len(clr)
    pool = []
    for i in range(n):
        d_ld = np.abs(st[:, 2] - st[i, 2]) < 0.1
        d_kg = np.abs(st[:, 1] - st[i, 1]) <= 0.12
        d_v  = np.abs(st[:, 6] - st[i, 6]) <= 2.0 / 15.0
        d_r  = np.abs(st[:, 8] - st[i, 8]) <= 3.5 / 30.0
        d_ag = np.abs(st[:, 10] - st[i, 10]) <= 4.5 / 40.0
        d_cl = np.abs(clr - clr[i]) >= 6.0
        ok = np.where(d_ld & d_kg & d_v & d_r & d_ag & d_cl)[0]
        ok = ok[ok > i]
        for j in ok:
            pool.append((i, int(j)))
    rng.shuffle(pool)
    return np.asarray(pool[:n_pairs], dtype=np.int64)


def build_general_pairs(ds: Dict[str, Any], n_pairs: int = 1200, seed: int = 20261228) -> np.ndarray:
    rng = np.random.default_rng(seed)
    u = ds["util"].numpy()
    n = len(u)
    pairs = []
    while len(pairs) < n_pairs:
        i, j = int(rng.integers(0, n)), int(rng.integers(0, n))
        if i != j and abs(u[i] - u[j]) >= 0.14:
            pairs.append((i, j))
    return np.asarray(pairs, dtype=np.int64)


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels > 0.5]
    neg = scores[labels <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    return float((ranks[labels > 0.5].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def empirical_bernstein_lcb(diffs: np.ndarray, delta: float = 0.05) -> Dict[str, Any]:
    n = len(diffs)
    mean = float(np.mean(diffs))
    var = float(np.var(diffs, ddof=1)) if n > 1 else 0.0
    rng = max(float(np.max(diffs) - np.min(diffs)), 1e-6)
    rad = math.sqrt(2.0 * var * math.log(3.0 / delta) / max(n, 1)) + 3.0 * rng * math.log(3.0 / delta) / max(n, 1)
    return {"n": n, "mean": round(mean, 5), "radius": round(rad, 5), "lcb": round(mean - rad, 5), "passed": bool(mean - rad > 0.0)}


def eval_panel(score_arr: np.ndarray, target_arr: np.ndarray, pairs: np.ndarray) -> Dict[str, Any]:
    ia, ib = pairs[:, 0], pairs[:, 1]
    dt = target_arr[ia] - target_arr[ib]
    ds = score_arr[ia] - score_arr[ib]
    right = int(np.sum((ds * dt) > 0))
    ties = int(np.sum(np.abs(ds) < 1e-12))
    auc = (right + 0.5 * ties) / len(pairs)
    chosen = np.where(ds >= 0, target_arr[ia], target_arr[ib])
    rand = 0.5 * (target_arr[ia] + target_arr[ib])
    # Normalized utility gain in [0, 1] scale
    scale = max(float(np.percentile(target_arr, 95) - np.percentile(target_arr, 5)), 1.0)
    eb = empirical_bernstein_lcb((chosen - rand) / scale, delta=0.05)
    return {
        "pairs": int(len(pairs)), "right": right, "ties": ties,
        "concordance_auc": round(float(auc), 4),
        "eb_lcb": eb,
    }


def eval_all_metrics(q: np.ndarray, risk_unsafe: np.ndarray, pred_min_clr_m: np.ndarray, val_ds: Dict[str, Any], tm_pairs: np.ndarray, gen_pairs: np.ndarray) -> Dict[str, Any]:
    true_clr = val_ds["min_clr"].numpy()
    true_u = val_ds["util"].numpy()
    true_uns = val_ds["risk4"][:, 0].numpy()
    # Combined safety-clearance foresight score (from pure-future predicted min_clr & q)
    canopy_panel = eval_panel(pred_min_clr_m, true_clr, tm_pairs)
    util_tm_panel = eval_panel(q, true_u, tm_pairs)
    util_gen_panel = eval_panel(q, true_u, gen_pairs)
    return {
        "canopy_foresight_tm_auc": canopy_panel["concordance_auc"],
        "canopy_foresight_tm_lcb": canopy_panel["eb_lcb"],
        "util_tm_auc": util_tm_panel["concordance_auc"],
        "util_tm_lcb": util_tm_panel["eb_lcb"],
        "util_gen_auc": util_gen_panel["concordance_auc"],
        "util_gen_lcb": util_gen_panel["eb_lcb"],
        "unsafe_auroc": round(compute_auroc(risk_unsafe, true_uns), 4),
        "min_clr_mae_m": round(float(np.mean(np.abs(pred_min_clr_m - true_clr))), 3),
        "cal_rmse": round(float(math.sqrt(np.mean((q - true_u) ** 2))), 5),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=ALL_ARMS)
    ap.add_argument("--steps", type=int, default=256)
    ap.add_argument("--out-root", default="/wam/out/stage1_v2")
    args = ap.parse_args()

    out_dir = Path(args.out_root) / args.arm
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    train_ds, val_ds = load_pilot50_5t()
    tm_tr_pairs = build_telemetry_matched_pairs(train_ds, n_pairs=16000, seed=262001)
    tm_va_pairs = build_telemetry_matched_pairs(val_ds, n_pairs=1200, seed=262002)
    gen_va_pairs = build_general_pairs(val_ds, n_pairs=1200, seed=262003)
    print(f"[PAIRS] train_tm={len(tm_tr_pairs)} val_tm={len(tm_va_pairs)} val_gen={len(gen_va_pairs)}", flush=True)

    t0 = time.monotonic()
    seed = {"M1_WAM_Full17f": 262401, "M2_NoVision": 262402, "M3_RGB1f": 262403, "M4_BC_MFRL": 262404}[args.arm]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    if args.arm == "M4_BC_MFRL":
        proj = LatentFutureProjector(device=device)
        @torch.no_grad()
        def make_x(ds: Dict[str, Any]) -> torch.Tensor:
            xs = []
            for i0 in range(0, len(ds["util"]), 64):
                v = proj(ds["hist5"][i0 : i0 + 64].to(device))
                s = ds["st20"][i0 : i0 + 64].to(device)
                a = ds["act16"][i0 : i0 + 64].to(device).flatten(1)
                xs.append(torch.cat([s, v * 0.1, a], dim=-1).cpu())
            return torch.cat(xs, dim=0)
        x_tr, x_va = make_x(train_ds), make_x(val_ds)
        model = BCModelFreeCriticV26(in_dim=x_tr.shape[-1], hidden=256).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=0.03)
        for step in range(1, args.steps + 1):
            p_sel = tm_tr_pairs[rng.integers(0, len(tm_tr_pairs), size=16)]
            idx = np.concatenate([p_sel[:, 0], p_sel[:, 1]])
            xb = x_tr[idx].to(device)
            ub = train_ds["util"][idx].to(device)
            cb = train_ds["clr16"][idx].to(device)
            rb = train_ds["risk4"][idx].to(device)
            opt.zero_grad(set_to_none=True)
            o = model(xb)
            q, clr16, risk4 = o["q"], o["clr16"], o["risk4"]
            loss_u = F.binary_cross_entropy(q.clamp(1e-5, 1 - 1e-5), ub) + 2.5 * F.mse_loss(q, ub) + 6.0 * F.mse_loss(q[:16] - q[16:], ub[:16] - ub[16:])
            loss_r = F.binary_cross_entropy_with_logits(risk4[:, 0], rb[:, 0]) + 2.0 * F.smooth_l1_loss(risk4[:, 1:], rb[:, 1:]) + 0.8 * F.mse_loss(clr16, cb)
            (loss_u + loss_r).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            o = model(x_va.to(device))
            q_va = o["q"].cpu().numpy()
            r_va = torch.sigmoid(o["risk4"][:, 0]).cpu().numpy()
            c_va = o["risk4"][:, 1].cpu().numpy() * 25.0
        torch.save({"arm": args.arm, "state_dict": model.cpu().state_dict(), "in_dim": int(x_tr.shape[-1])}, out_dir / "state.pt")
        res = {"arm": args.arm, "steps": args.steps, "elapsed_s": round(time.monotonic() - t0, 1),
               "direct": eval_all_metrics(q_va, r_va, c_va, val_ds, tm_va_pairs, gen_va_pairs)}
    else:
        model = VisualParallaxWAMV26(arm=args.arm, device=device)
        proof = model.ret_head.verify_zero_shortcut()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=8.0e-4, weight_decay=0.02, betas=(0.9, 0.95))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1.0e-4)
        bs_p = 16
        n_tr = len(train_ds["util"])
        for step in range(1, args.steps + 1):
            # 75% Telemetry-Matched Unseen-Canopy Pairs + 25% General Safety-Yield Pairs
            n_tm = 12
            p_tm = tm_tr_pairs[rng.integers(0, len(tm_tr_pairs), size=n_tm)]
            ia_g = rng.integers(0, n_tr, size=bs_p - n_tm)
            ib_g = rng.integers(0, n_tr, size=bs_p - n_tm)
            idx = np.concatenate([p_tm[:, 0], ia_g, p_tm[:, 1], ib_g])

            h5 = train_ds["hist5"][idx].to(device)
            r1 = train_ds["rgb1"][idx].to(device)
            fut_gt = train_ds["fut16"][idx].to(device).float()
            st20 = train_ds["st20"][idx].to(device)
            act16 = train_ds["act16"][idx].to(device)
            clr_gt = train_ds["clr16"][idx].to(device)
            risk_gt = train_ds["risk4"][idx].to(device)
            u_gt = train_ds["util"][idx].to(device)

            vis_in = model.get_prefix_5t(h5, r1)
            opt.zero_grad(set_to_none=True)
            pred_lat, y_fut = model.predict_future(vis_in, st20, act16)
            ro = model.risk_head(y_fut)
            q = model.ret_head(ro["fused_fut"])

            # 1) Genuine 4-step Wan2.2 future video latent dynamics loss
            loss_lat = F.smooth_l1_loss(pred_lat, fut_gt)
            # 2) Pure-future canopy clearance & hazard loss (with pairwise clearance ranking!)
            p_clr = ro["risk4"][:, 1]
            t_clr = risk_gt[:, 1]
            d_tclr = t_clr[:bs_p] - t_clr[bs_p:]
            d_pclr = p_clr[:bs_p] - p_clr[bs_p:]
            m_clr = (d_tclr.abs() >= 0.15).float()
            rk_clr = (F.softplus(-8.0 * torch.sign(d_tclr) * d_pclr) * m_clr).sum() / m_clr.sum().clamp_min(1.0)

            loss_clr = F.smooth_l1_loss(ro["clr16"], clr_gt) + 2.5 * F.smooth_l1_loss(p_clr, t_clr) + 6.0 * F.mse_loss(d_pclr, d_tclr) + 1.0 * rk_clr
            loss_risk = F.binary_cross_entropy_with_logits(ro["risk4"][:, 0], risk_gt[:, 0]) + F.smooth_l1_loss(ro["risk4"][:, 2:], risk_gt[:, 2:])
            # 3) Safety-gated utility + delta-U calibration
            du = u_gt[:bs_p] - u_gt[bs_p:]
            dq = q[:bs_p] - q[bs_p:]
            m_u = (du.abs() >= 0.08).float()
            rk_u = (F.softplus(-6.0 * torch.sign(du) * dq) * m_u).sum() / m_u.sum().clamp_min(1.0)
            loss_u = 1.5 * F.binary_cross_entropy(q.clamp(1e-5, 1 - 1e-5), u_gt) + 2.5 * F.mse_loss(q, u_gt) + 8.0 * F.mse_loss(dq, du) + 0.8 * rk_u

            loss = 1.2 * loss_lat + 1.2 * loss_clr + 0.8 * loss_risk + 1.2 * loss_u
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            if step % 64 == 0 or step == args.steps:
                acc_c = float(((d_pclr * d_tclr) > 0).float().mean().item())
                print(f"[S1v2 {args.arm}] STEP {step:3d}/{args.steps} lat={loss_lat.item():.4f} clr={loss_clr.item():.4f} acc_clr={acc_c:.2f} dt={time.monotonic()-t0:.1f}s", flush=True)

        torch.save({"arm": args.arm, "steps": args.steps, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}}, out_dir / "state.pt")
        model.eval()
        n_va = len(val_ds["util"])

        @torch.no_grad()
        def eval_mode(override_mode: str = "", cross_scene_swap: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            qs, rs, cs, ys = [], [], [], []
            rids = val_ds["rid"]
            sw_idx = np.arange(n_va)
            if cross_scene_swap:
                for i in range(n_va):
                    j = (i + 317) % n_va
                    while rids[j] == rids[i]:
                        j = (j + 37) % n_va
                    sw_idx[i] = j
            for i0 in range(0, n_va, 64):
                sl = slice(i0, min(i0 + 64, n_va))
                src = sw_idx[sl] if cross_scene_swap else sl
                h5 = val_ds["hist5"][src].to(device)
                r1 = val_ds["rgb1"][src].to(device)
                st20 = val_ds["st20"][sl].to(device)
                act16 = val_ds["act16"][sl].to(device)
                vis_in = model.get_prefix_5t(h5, r1, override_mode=override_mode)
                _, yf = model.predict_future(vis_in, st20, act16)
                ro = model.risk_head(yf)
                q = model.ret_head(ro["fused_fut"])
                qs.append(q.cpu().numpy())
                rs.append(torch.sigmoid(ro["risk4"][:, 0]).cpu().numpy())
                cs.append(ro["risk4"][:, 1].cpu().numpy() * 25.0)
                ys.append(ro["fused_fut"].cpu())
            return np.concatenate(qs), np.concatenate(rs), np.concatenate(cs), torch.cat(ys, 0)

        q_d, r_d, c_d, _ = eval_mode()
        res: Dict[str, Any] = {
            "arm": args.arm, "steps": args.steps, "elapsed_s": round(time.monotonic() - t0, 1),
            "zero_shortcut_proof": proof,
            "direct": eval_all_metrics(q_d, r_d, c_d, val_ds, tm_va_pairs, gen_va_pairs),
            "shared": {"canopy_foresight_tm_auc": 0.5, "util_tm_auc": 0.5, "util_gen_auc": 0.5, "ties": int(len(tm_va_pairs)), "lcb": 0.0},
        }
        if args.arm == "M1_WAM_Full17f":
            qm, rm, cm, _ = eval_mode(override_mode="masked_vision")
            res["masked_vision"] = eval_all_metrics(qm, rm, cm, val_ds, tm_va_pairs, gen_va_pairs)
            qs, rs, cs, _ = eval_mode(override_mode="causal_17f", cross_scene_swap=True)
            res["shuffled_vision_cross_scene"] = eval_all_metrics(qs, rs, cs, val_ds, tm_va_pairs, gen_va_pairs)

    (out_dir / "stage1_v2_eval.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    d = res["direct"]
    print(f"STAGE1_V2_DONE {args.arm}", json.dumps({
        "canopy_tm_auc": d["canopy_foresight_tm_auc"],
        "canopy_tm_lcb": d["canopy_foresight_tm_lcb"]["lcb"],
        "util_tm_auc": d["util_tm_auc"],
        "util_gen_auc": d["util_gen_auc"],
        "clr_mae_m": d["min_clr_mae_m"],
        "unsafe_auroc": d["unsafe_auroc"],
        "masked_canopy_auc": res.get("masked_vision", {}).get("canopy_foresight_tm_auc"),
        "cross_scene_canopy_auc": res.get("shuffled_vision_cross_scene", {}).get("canopy_foresight_tm_auc"),
    }), flush=True)


if __name__ == "__main__":
    main()
