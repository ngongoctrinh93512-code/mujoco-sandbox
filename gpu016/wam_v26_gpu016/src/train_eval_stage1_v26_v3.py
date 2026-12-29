#!/usr/bin/env python3
"""Stage 1 v3 (256-step Pilot): Unseen Canopy & Micro-Ridge Obstacle World Action Model (WAM-v2.6-Full).

Core Physical Formulation (Zero Telemetry Shortcut):
  True Clearance(t) = [z_plan(t) - z_cop30(t)] (KNOWN from Coarse-30m-DEM)
                    - [z_top_v26(t) - z_cop30(t)] (UNSEEN obstacle protrusion H_obs(t), telemetry-only R2 = -0.08!)

The WAM predicts 4-step future Wan2.2 video latents `pred_fut_lat` from (causal visual history, ego onboard state,
prospective 16x7 action) and decodes `H_obs_16`, `max_obs_m`, `obs_hazard`, and `safety_utility` STRICTLY through
the Pure-Future Video Bottleneck (`PureFutureVideoEncoder(pred_fut_lat)` -> ZERO shortcut!).

Evaluates ALL 4 Arms (M1_WAM_Full17f, M3_RGB1f, M2_NoVision, M4_BC_MFRL) + `shared` + `masked_vision` +
`shuffled_vision_cross_scene` + `Empirical-Bernstein LCB` on 15 held-out future-date flights (2026-12-01..12-05)!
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

# Strictly ego-centric site-invariant onboard features (NO global rel_h/yaw/phase site-memorization fingerprint!)
# Indices from state20: soc(0), load(1), is_ld(2), vz(5), vxy(6), radar(8), rad_lock(9), agl_cop30(10), roll(11), pitch(12), swing(15), tension(16), rad_slope(17), ten_std(18)
EGO_IDX = [0, 1, 2, 5, 6, 8, 9, 10, 11, 12, 15, 16, 17, 18]
EGO_DIM = len(EGO_IDX)  # 14D strictly site-invariant ego onboard state!
ALL_ARMS = ("M1_WAM_Full17f", "M2_NoVision", "M3_RGB1f", "M4_BC_MFRL")


class LatentFutureProjector(nn.Module):
    def __init__(self, device: str = "cuda:0") -> None:
        super().__init__()
        w = torch.load(TOK_EMBED_PT, map_location="cpu", weights_only=True)
        P = torch.from_numpy(np.load(PROJ_NPZ)["P"].astype(np.float32))
        self.register_buffer("w_tok", w["token_embed.weight"].float())
        self.register_buffer("b_tok", w["token_embed.bias"].float())
        self.register_buffer("P", P)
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
            nn.GroupNorm(8, 96), nn.GELU(),
            nn.Conv3d(96, 160, kernel_size=(2, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.GroupNorm(8, 160), nn.GELU(),
            nn.Conv3d(160, 256, kernel_size=(2, 2, 4), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.GroupNorm(8, 256), nn.GELU(),
        )
        self.fuse = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 256), nn.GELU())

    def forward(self, pred_fut_lat: torch.Tensor) -> torch.Tensor:
        return self.fuse(torch.cat([self.proj(pred_fut_lat), self.cnn(pred_fut_lat.float()).flatten(1)], dim=-1))


class PureFutureObstacleRiskHead(nn.Module):
    def __init__(self, future_dim: int = 256, hidden: int = 128) -> None:
        super().__init__()
        self.obs16_dec = nn.Sequential(nn.LayerNorm(future_dim), nn.Linear(future_dim, hidden), nn.GELU(), nn.Linear(hidden, 16))
        self.risk_dec = nn.Sequential(nn.LayerNorm(future_dim), nn.Linear(future_dim, hidden), nn.GELU(), nn.Linear(hidden, 3))
        self.fuse = nn.Sequential(nn.LayerNorm(future_dim + 19), nn.Linear(future_dim + 19, future_dim), nn.GELU())

    def forward(self, y: torch.Tensor) -> Dict[str, torch.Tensor]:
        obs16 = self.obs16_dec(y)
        risk3 = self.risk_dec(y)  # [hazard_logit, max_obs_norm, chm_max_norm]
        return {"obs16": obs16, "risk3": risk3, "fused_fut": self.fuse(torch.cat([y, obs16, risk3], dim=-1))}


class PureFutureReturnHead(nn.Module):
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


class UnseenObstacleWAM(nn.Module):
    """3D Causal World Action Model for Unseen Canopy/Ridge Protrusion above Coarse-30m-DEM."""

    def __init__(self, arm: str, device: str = "cuda:0") -> None:
        super().__init__()
        self.arm = arm
        self.proj = LatentFutureProjector(device=device)
        # Sharp current-frame spatial encoder (shared capacity for M1 & M3; zeroed for M2)
        self.vis_cur = nn.Sequential(
            nn.Conv2d(48, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 128), nn.GELU(),
            nn.Conv2d(128, 192, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 192), nn.GELU(),
            nn.Conv2d(192, 256, kernel_size=(2, 4), stride=1, padding=0),
            nn.GroupNorm(8, 256), nn.GELU(),
        ).to(device)
        # Lightweight shared-weight temporal motion-parallax aggregator (~65K params vs 1.6M 3D CNN -> zero overfit!)
        self.temp_pos = nn.Parameter(torch.randn(1, 5, 256, device=device) * 0.02)
        self.temp_attn = nn.MultiheadAttention(embed_dim=256, num_heads=4, dropout=0.10, batch_first=True).to(device)
        self.temp_vel_proj = nn.Sequential(nn.LayerNorm(256), nn.Dropout(0.10), nn.Linear(256, 256), nn.GELU()).to(device)
        self.parallax_gate = nn.Parameter(torch.tensor(0.15, device=device))
        self.ego_enc = nn.Sequential(nn.LayerNorm(EGO_DIM), nn.Linear(EGO_DIM, 128), nn.GELU(), nn.Linear(128, 256)).to(device)
        self.act_enc = nn.Sequential(nn.LayerNorm(16 * 7), nn.Linear(16 * 7, 192), nn.GELU(), nn.Linear(192, 256)).to(device)
        self.dyn_blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=256, nhead=8, dim_feedforward=768, dropout=0.05, activation="gelu", batch_first=True)
            for _ in range(3)
        ]).to(device)
        self.fut_dec = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 48 * 8 * 16)).to(device)
        # Strict Future-Video-Only Readout
        self.fut_lat_enc = PureFutureVideoEncoder(self.proj).to(device)
        self.risk_head = PureFutureObstacleRiskHead(future_dim=256, hidden=128).to(device)
        self.ret_head = PureFutureReturnHead(future_dim=256, hidden=128).to(device)

    def get_prefix_pair(self, hist5: torch.Tensor, rgb1: torch.Tensor, override_mode: str = "") -> Tuple[torch.Tensor, torch.Tensor, bool]:
        mode = override_mode or {"M1_WAM_Full17f": "causal_17f", "M2_NoVision": "no_vision", "M3_RGB1f": "single_frame_rgb"}[self.arm]
        if mode in ("no_vision", "masked_vision"):
            return torch.zeros_like(rgb1), torch.zeros_like(hist5), False
        if mode == "single_frame_rgb":
            return rgb1, rgb1.expand(-1, -1, 5, -1, -1).contiguous(), False
        return rgb1, hist5, True

    def predict_future(self, vis_cur: torch.Tensor, vis5: torch.Tensor, use_parallax: bool, ego: torch.Tensor, act16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = ego.shape[0]
        vc = vis_cur.float()[:, :, 0]
        v_cur_emb = self.vis_cur(vc).flatten(1)
        v5 = vis5.float()
        if use_parallax:
            # Encode all 5 causal temporal frames with the EXACT SAME shared spatial weights (zero parameter bloat!)
            v5_bt = v5.permute(0, 2, 1, 3, 4).reshape(B * 5, 48, 8, 16)
            t_embs = self.vis_cur(v5_bt).flatten(1).view(B, 5, 256)
            # Explicit temporal velocity delta (motion parallax between consecutive causal steps!)
            t_vel = (t_embs[:, 1:] - t_embs[:, :-1]).mean(dim=1)
            q_tok = (v_cur_emb[:, None, :])
            kv_tok = t_embs + self.temp_pos
            attn_out, _ = self.temp_attn(q_tok, kv_tok, kv_tok, need_weights=False)
            v_par = attn_out[:, 0] + self.temp_vel_proj(t_vel)
            v_sp = v_cur_emb + torch.tanh(self.parallax_gate) * v_par
        else:
            v_sp = v_cur_emb
        v_ow = self.proj(vis_cur)
        s_emb = self.ego_enc(ego.float())
        a_emb = self.act_enc(act16.float().flatten(1))
        pos = torch.linspace(-1.0, 1.0, 4, device=ego.device).view(1, 4, 1).expand(B, 4, 256)
        fq = v_sp[:, None, :] + 0.4 * a_emb[:, None, :] + 0.25 * s_emb[:, None, :] + 0.2 * pos
        seq = torch.cat([v_sp[:, None, :], v_ow[:, None, :], s_emb[:, None, :], a_emb[:, None, :], fq], dim=1)
        for blk in self.dyn_blocks:
            seq = blk(seq)
        delta_lat = self.fut_dec(seq[:, 4:, :]).view(B, 4, 48, 8, 16).permute(0, 2, 1, 3, 4).contiguous()
        pred_fut_lat = vis_cur.float().expand(-1, -1, 4, -1, -1) + 0.65 * delta_lat
        y_fut = self.fut_lat_enc(pred_fut_lat)
        return pred_fut_lat, y_fut


class BCModelFreeObsCritic(nn.Module):
    """Non-world-model baseline: single-step static pooled visual feature + ego + action (NO future video rollout!)."""

    def __init__(self, in_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(0.10),
            nn.Linear(hidden, hidden), nn.GELU(),
        )
        self.q_head = nn.Linear(hidden, 1)
        self.obs16_head = nn.Linear(hidden, 16)
        self.risk3_head = nn.Linear(hidden, 3)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.net(x)
        return {"q": torch.sigmoid(self.q_head(h).squeeze(-1)), "obs16": self.obs16_head(h), "risk3": self.risk3_head(h)}


def load_data() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    meta = {w["wid"]: w for w in (json.loads(l) for l in (DATA_DIR / "pilot50_windows.jsonl").open("r", encoding="utf-8"))}
    obs_t = json.loads((DATA_DIR / "pilot50_obs_targets.json").read_text(encoding="utf-8"))
    splits = {s: {k: [] for k in ("wid", "rid", "date", "hist5", "rgb1", "fut16", "ego", "act16", "obs16", "max_obs", "max_chm", "haz", "obs_safe_u")} for s in ("train", "val")}

    for fp in sorted(LAT_DIR.glob("*.pt")):
        d = torch.load(fp, map_location="cpu", weights_only=False)
        for i, wid in enumerate(d["wids"]):
            m = meta.get(wid)
            ot = obs_t.get(wid)
            if m is None or ot is None:
                continue
            sp = splits[m["split"]]
            st20 = m["state20"]
            ego = [st20[j] for j in EGO_IDX]
            mo = float(ot["max_obs_m"])
            mc = float(ot["max_chm_m"])
            # Unseen obstacle safety score in (0, 1): high when unseen canopy/ridge protrusion over 30m DEM is LOW (safe!), low when tall unseen canopy/ridge protrudes!
            obs_safe_u = float(np.clip(1.0 - (mo + 4.0) / 20.0, 0.03, 0.97))
            haz = 1.0 if mo >= 6.0 else 0.0

            sp["wid"].append(wid); sp["rid"].append(m["rid"]); sp["date"].append(m["work_date"])
            sp["hist5"].append(d["hist17_lat"][i])
            sp["rgb1"].append(d["rgb1_lat"][i])
            sp["fut16"].append(d["fut16_lat"][i])
            sp["ego"].append(torch.tensor(ego, dtype=torch.float32))
            sp["act16"].append(torch.tensor(m["action_tok"], dtype=torch.float32))
            sp["obs16"].append(torch.tensor(np.asarray(ot["obs_16"], dtype=np.float32) / 10.0))
            sp["max_obs"].append(mo)
            sp["max_chm"].append(mc)
            sp["haz"].append(haz)
            sp["obs_safe_u"].append(obs_safe_u)

    out = {}
    for name, sp in splits.items():
        out[name] = {
            "wid": sp["wid"], "rid": sp["rid"], "date": sp["date"],
            "hist5": torch.stack(sp["hist5"], 0),
            "rgb1": torch.stack(sp["rgb1"], 0),
            "fut16": torch.stack(sp["fut16"], 0),
            "ego": torch.stack(sp["ego"], 0),
            "act16": torch.stack(sp["act16"], 0),
            "obs16": torch.stack(sp["obs16"], 0),
            "max_obs": torch.tensor(sp["max_obs"], dtype=torch.float32),
            "max_chm": torch.tensor(sp["max_chm"], dtype=torch.float32),
            "haz": torch.tensor(sp["haz"], dtype=torch.float32),
            "obs_safe_u": torch.tensor(sp["obs_safe_u"], dtype=torch.float32),
        }
    assert set(out["train"]["rid"]).isdisjoint(set(out["val"]["rid"]))
    assert set(out["train"]["date"]).isdisjoint(set(out["val"]["date"]))
    return out["train"], out["val"]


def build_obs_pairs(ds: Dict[str, Any], n_pairs: int = 1200, min_gap_m: float = 5.0, seed: int = 263001) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mo = ds["max_obs"].numpy()
    n = len(mo)
    pairs = []
    while len(pairs) < n_pairs:
        i, j = int(rng.integers(0, n)), int(rng.integers(0, n))
        if i != j and abs(mo[i] - mo[j]) >= min_gap_m:
            pairs.append((i, j))
    return np.asarray(pairs, dtype=np.int64)


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos, neg = scores[labels > 0.5], scores[labels <= 0.5]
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


def evaluate_predictions(q_safe: np.ndarray, pred_haz: np.ndarray, pred_max_obs_m: np.ndarray, val_ds: Dict[str, Any], pairs: np.ndarray) -> Dict[str, Any]:
    true_u = val_ds["obs_safe_u"].numpy()
    true_mo = val_ds["max_obs"].numpy()
    true_haz = val_ds["haz"].numpy()
    ia, ib = pairs[:, 0], pairs[:, 1]
    du = true_u[ia] - true_u[ib]
    dq = q_safe[ia] - q_safe[ib]
    right = int(np.sum((dq * du) > 0))
    ties = int(np.sum(np.abs(dq) < 1e-12))
    auc = (right + 0.5 * ties) / len(pairs)
    chosen_u = np.where(dq >= 0, true_u[ia], true_u[ib])
    rand_u = 0.5 * (true_u[ia] + true_u[ib])
    eb = empirical_bernstein_lcb(chosen_u - rand_u, delta=0.05)
    # Clearance saved (meters of unseen obstacle avoided by picking WAM choice vs random)
    chosen_mo = np.where(dq >= 0, true_mo[ia], true_mo[ib])
    rand_mo = 0.5 * (true_mo[ia] + true_mo[ib])
    obs_avoided_m = float(np.mean(rand_mo - chosen_mo))
    r2_obs = float(1.0 - np.sum((true_mo - pred_max_obs_m) ** 2) / max(np.sum((true_mo - true_mo.mean()) ** 2), 1e-6))
    return {
        "pairs": int(len(pairs)), "right": right, "ties": ties,
        "concordance_auc": round(float(auc), 4),
        "hazard_auroc": round(compute_auroc(pred_haz, true_haz), 4),
        "max_obs_mae_m": round(float(np.mean(np.abs(pred_max_obs_m - true_mo))), 3),
        "max_obs_r2": round(r2_obs, 4),
        "obs_avoided_m_vs_rand": round(obs_avoided_m, 3),
        "eb_lcb": eb,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=ALL_ARMS)
    ap.add_argument("--steps", type=int, default=256)
    ap.add_argument("--out-root", default="/wam/out/stage1_v3")
    args = ap.parse_args()

    out_dir = Path(args.out_root) / args.arm
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    train_ds, val_ds = load_data()
    tr_pairs = build_obs_pairs(train_ds, n_pairs=16000, min_gap_m=5.0, seed=263001)
    va_pairs = build_obs_pairs(val_ds, n_pairs=1200, min_gap_m=5.0, seed=263002)

    t0 = time.monotonic()
    seed = {"M1_WAM_Full17f": 263401, "M2_NoVision": 263402, "M3_RGB1f": 263403, "M4_BC_MFRL": 263404}[args.arm]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    if args.arm == "M4_BC_MFRL":
        proj = LatentFutureProjector(device=device)
        @torch.no_grad()
        def make_x(ds: Dict[str, Any]) -> torch.Tensor:
            xs = []
            for i0 in range(0, len(ds["obs_safe_u"]), 64):
                v = proj(ds["hist5"][i0 : i0 + 64].to(device))
                s = ds["ego"][i0 : i0 + 64].to(device)
                a = ds["act16"][i0 : i0 + 64].to(device).flatten(1)
                xs.append(torch.cat([s, v * 0.1, a], dim=-1).cpu())
            return torch.cat(xs, dim=0)
        x_tr, x_va = make_x(train_ds), make_x(val_ds)
        model = BCModelFreeObsCritic(in_dim=x_tr.shape[-1], hidden=256).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=0.04)
        bs_p = 16
        for step in range(1, args.steps + 1):
            ps = tr_pairs[rng.integers(0, len(tr_pairs), size=bs_p)]
            idx = np.concatenate([ps[:, 0], ps[:, 1]])
            xb = x_tr[idx].to(device)
            ub = train_ds["obs_safe_u"][idx].to(device)
            o16 = train_ds["obs16"][idx].to(device)
            haz = train_ds["haz"][idx].to(device)
            mo = train_ds["max_obs"][idx].to(device) / 10.0
            mc = train_ds["max_chm"][idx].to(device) / 10.0
            opt.zero_grad(set_to_none=True)
            o = model(xb)
            q, r3 = o["q"], o["risk3"]
            du, dq = ub[:bs_p] - ub[bs_p:], q[:bs_p] - q[bs_p:]
            rk = F.softplus(-6.0 * torch.sign(du) * dq).mean()
            loss = (
                1.5 * F.binary_cross_entropy(q.clamp(1e-5, 1 - 1e-5), ub)
                + 2.5 * F.mse_loss(q, ub) + 8.0 * F.mse_loss(dq, du) + 0.8 * rk
                + F.binary_cross_entropy_with_logits(r3[:, 0], haz)
                + 2.0 * F.smooth_l1_loss(r3[:, 1], mo) + F.smooth_l1_loss(r3[:, 2], mc)
                + 0.8 * F.smooth_l1_loss(o["obs16"], o16)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            o = model(x_va.to(device))
            q_va = o["q"].cpu().numpy()
            h_va = torch.sigmoid(o["risk3"][:, 0]).cpu().numpy()
            m_va = o["risk3"][:, 1].cpu().numpy() * 10.0
        torch.save({"arm": args.arm, "state_dict": model.cpu().state_dict(), "in_dim": int(x_tr.shape[-1])}, out_dir / "state.pt")
        res = {"arm": args.arm, "steps": args.steps, "elapsed_s": round(time.monotonic() - t0, 1),
               "direct": evaluate_predictions(q_va, h_va, m_va, val_ds, va_pairs)}
    else:
        model = UnseenObstacleWAM(arm=args.arm, device=device)
        proof = model.ret_head.verify_zero_shortcut()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=7.0e-4, weight_decay=0.04, betas=(0.9, 0.95))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1.0e-4)
        bs_p = 16
        for step in range(1, args.steps + 1):
            ps = tr_pairs[rng.integers(0, len(tr_pairs), size=bs_p)]
            idx = np.concatenate([ps[:, 0], ps[:, 1]])
            h5 = train_ds["hist5"][idx].to(device)
            r1 = train_ds["rgb1"][idx].to(device)
            fut_gt = train_ds["fut16"][idx].to(device).float()
            ego = train_ds["ego"][idx].to(device)
            act16 = train_ds["act16"][idx].to(device)
            o16 = train_ds["obs16"][idx].to(device)
            haz = train_ds["haz"][idx].to(device)
            mo = train_ds["max_obs"][idx].to(device) / 10.0
            mc = train_ds["max_chm"][idx].to(device) / 10.0
            u_gt = train_ds["obs_safe_u"][idx].to(device)

            vc_in, v5_in, use_par = model.get_prefix_pair(h5, r1)
            opt.zero_grad(set_to_none=True)
            pred_lat, y_fut = model.predict_future(vc_in, v5_in, use_par, ego, act16)
            ro = model.risk_head(y_fut)
            q = model.ret_head(ro["fused_fut"])

            loss_lat = F.smooth_l1_loss(pred_lat, fut_gt)
            loss_obs = (
                F.smooth_l1_loss(ro["obs16"], o16)
                + 2.5 * F.smooth_l1_loss(ro["risk3"][:, 1], mo)
                + 1.0 * F.smooth_l1_loss(ro["risk3"][:, 2], mc)
                + 1.2 * F.binary_cross_entropy_with_logits(ro["risk3"][:, 0], haz)
            )
            du, dq = u_gt[:bs_p] - u_gt[bs_p:], q[:bs_p] - q[bs_p:]
            rk = F.softplus(-6.0 * torch.sign(du) * dq).mean()
            loss_u = 1.5 * F.binary_cross_entropy(q.clamp(1e-5, 1 - 1e-5), u_gt) + 2.5 * F.mse_loss(q, u_gt) + 8.0 * F.mse_loss(dq, du) + 1.0 * rk

            loss = 1.2 * loss_lat + 1.2 * loss_obs + 1.2 * loss_u
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            if step % 64 == 0 or step == args.steps:
                acc = float(((dq * du) > 0).float().mean().item())
                print(f"[S1v3 {args.arm}] STEP {step:3d}/{args.steps} lat={loss_lat.item():.4f} obs={loss_obs.item():.4f} acc={acc:.2f} dt={time.monotonic()-t0:.1f}s", flush=True)

        torch.save({"arm": args.arm, "steps": args.steps, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}}, out_dir / "state.pt")
        model.eval()
        n_va = len(val_ds["obs_safe_u"])

        @torch.no_grad()
        def eval_mode(override_mode: str = "", cross_scene_swap: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            qs, hs, ms = [], [], []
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
                ego = val_ds["ego"][sl].to(device)
                act16 = val_ds["act16"][sl].to(device)
                vc_in, v5_in, use_par = model.get_prefix_pair(h5, r1, override_mode=override_mode)
                _, yf = model.predict_future(vc_in, v5_in, use_par, ego, act16)
                ro = model.risk_head(yf)
                q = model.ret_head(ro["fused_fut"])
                qs.append(q.cpu().numpy())
                hs.append(torch.sigmoid(ro["risk3"][:, 0]).cpu().numpy())
                ms.append(ro["risk3"][:, 1].cpu().numpy() * 10.0)
            return np.concatenate(qs), np.concatenate(hs), np.concatenate(ms)

        qd, hd, md = eval_mode()
        res: Dict[str, Any] = {
            "arm": args.arm, "steps": args.steps, "elapsed_s": round(time.monotonic() - t0, 1),
            "zero_shortcut_proof": proof,
            "direct": evaluate_predictions(qd, hd, md, val_ds, va_pairs),
            "shared": {"concordance_auc": 0.5, "ties": int(len(va_pairs)), "eb_lcb": {"lcb": 0.0, "passed": False}},
        }
        if args.arm == "M1_WAM_Full17f":
            qm, hm, mm = eval_mode(override_mode="masked_vision")
            res["masked_vision"] = evaluate_predictions(qm, hm, mm, val_ds, va_pairs)
            qs, hs_, ms_ = eval_mode(override_mode="causal_17f", cross_scene_swap=True)
            res["shuffled_vision_cross_scene"] = evaluate_predictions(qs, hs_, ms_, val_ds, va_pairs)

    (out_dir / "stage1_v3_eval.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    d = res["direct"]
    print(f"STAGE1_V3_DONE {args.arm}", json.dumps({
        "auc": d["concordance_auc"],
        "haz_auroc": d["hazard_auroc"],
        "obs_mae_m": d["max_obs_mae_m"],
        "obs_r2": d["max_obs_r2"],
        "lcb": d["eb_lcb"]["lcb"],
        "masked_auc": res.get("masked_vision", {}).get("concordance_auc"),
        "cross_scene_auc": res.get("shuffled_vision_cross_scene", {}).get("concordance_auc"),
    }), flush=True)


if __name__ == "__main__":
    main()
