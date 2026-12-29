"""Core Neural Modules & Losses for Swap-WAM v2.6 (Pure-Future Bottleneck + Visual Causality + BC/MF-RL).

Key architectural breakthroughs over E60-E64:
  1) PureFutureReturnHead:
       Strictly reads ONLY action-conditioned denoised future latents `z_{t+1:t+H}` (+ decoded future risk
       features). Completely severs `ha(x)` and direct concatenation of `x` (action ID / current static state).
       Architecturally eliminates `pred ≈ shared` shortcutting!
  2) PureFutureRiskHead:
       Explicitly predicts future canopy clearance (`aux44` 48D), loaded sling swing `q_std`, overload
       putdown probability, low-SOC voltage-sag probability, and 4.5m bundle-tip contact probability strictly
       from `z_{t+1:t+H}` and injects them into the PureFutureReturnHead bottleneck.
  3) VisualModalityAdapter:
       Deterministic modality control for Table 2 Visual Causality Ablations:
         - `causal_17f`: Full 17-frame causal Wan-VAE video prefix
         - `single_frame_rgb`: Latest single frame I_t only
         - `no_vision`: Visual prefix strictly zeroed (telemetry-only)
         - `masked_vision`: Test-time zero-masked visual input on trained 17f model
         - `shuffled_vision`: Test-time deterministically permuted temporal frames on trained 17f model
  4) BCModelFreePolicy:
       Behavior Cloning Selector + Model-Free Q-Critic (`DirectCritic` with CQL/IQL advantage calibration)
       on identical 20D onboard telemetry + visual history features (NO world-model future rollout).
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PureFutureRiskHead(nn.Module):
    """Decodes explicit future physical & safety risks strictly from denoised future latents z_{t+1:t+H}.

    Inputs:
      y: [..., 256] projected future latent representation per action (or per sample K).
    Outputs dict:
      - aux44:      [..., 48] (16 steps x [active_logit, norm_clearance, norm_time], compatible with aux44.loss)
      - risk_vec:   [..., 4]  ([pred_q_std_norm, overload_logit, low_soc_logit, bundle_tip_logit])
      - fused_fut:  [..., 256] (compact 256D future feature combining latent [0:204] + aux44 [48] + risk [4])
    """

    def __init__(self, future_dim: int = 256, hidden: int = 128) -> None:
        super().__init__()
        self.future_dim = int(future_dim)
        self.aux44_dec = nn.Sequential(
            nn.LayerNorm(future_dim),
            nn.Linear(future_dim, 96),
            nn.GELU(),
            nn.Linear(96, 48),
        )
        self.risk_dec = nn.Sequential(
            nn.LayerNorm(future_dim),
            nn.Linear(future_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 4),
        )

    def forward(self, y: torch.Tensor) -> Dict[str, torch.Tensor]:
        assert y.shape[-1] == self.future_dim, f"Expected last dim {self.future_dim}, got {y.shape}"
        aux44_out = self.aux44_dec(y)
        risk_out = self.risk_dec(y)
        # Preserve latent info [0:204] + clamped aux44 [48] + clamped risk [4] = 256D pure-future vector
        fused = torch.cat(
            [
                y[..., :204],
                aux44_out.clamp(-5.0, 5.0),
                risk_out.clamp(-5.0, 5.0),
            ],
            dim=-1,
        )
        return {
            "aux44": aux44_out,
            "risk_vec": risk_out,
            "fused_fut": fused,
        }


class PureFutureReturnHead(nn.Module):
    """Pure-Future Bottleneck Return & Safety-Calibrated Value Head.

    CRITICAL ARCHITECTURAL GUARANTEE:
      `forward(future, x=None)` IGNORES `x` completely!
      Every scalar utility prediction `q in (0, 1)` is computed STRICTLY from the world model's
      action-conditioned denoised future representation `z_{t+1:t+H}` (shape `[N, A, F]` or `[N, A, K, F]`).
      There is NO `ha(x)` linear shortcut and NO concatenation with static state or action ID!
    """

    def __init__(self, future_dim: int = 256, hidden: int = 128, dropout: float = 0.05) -> None:
        super().__init__()
        self.config = {"future_dim": int(future_dim), "hidden": int(hidden), "dropout": float(dropout)}
        self.net = nn.Sequential(
            nn.LayerNorm(future_dim),
            nn.Linear(future_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )
        # Separate safety-gate logit strictly from future latent to depress unsafe actions cleanly
        self.safety_gate = nn.Sequential(
            nn.LayerNorm(future_dim),
            nn.Linear(future_dim, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, future: torch.Tensor, x: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Intentionally accept optional `x` ONLY for API compatibility; NEVER read `x`!
        del x
        assert future.ndim in (3, 4) and future.shape[-1] == self.config["future_dim"], (
            f"Expected future [N,A,F] or [N,A,K,F] with F={self.config['future_dim']}, got {tuple(future.shape)}"
        )
        val_prob = self.net(future).squeeze(-1).sigmoid()
        safe_prob = self.safety_gate(future).squeeze(-1).sigmoid()
        # Smooth calibrated utility in (0, 1): high value AND high future safety
        q = val_prob * (0.15 + 0.85 * safe_prob)
        if future.ndim == 4:
            # Average probabilities across K stochastic diffusion rollouts (Eq. 22)
            return q.mean(dim=2)
        return q

    @torch.no_grad()
    def verify_zero_shortcut(self, batch: int = 2, n_actions: int = 6, k_samples: int = 2) -> Dict[str, float]:
        """Mathematical proof test: perturbing x changes output by 0.0; shared future collapses variance to 0.0."""
        was_training = self.training
        self.eval()
        dev = next(self.parameters()).device
        fut = torch.randn(batch, n_actions, k_samples, self.config["future_dim"], device=dev)
        x1 = torch.randn(batch, n_actions, 64, device=dev)
        x2 = torch.randn(batch, n_actions, 64, device=dev) * 100.0
        q1 = self.forward(fut, x=x1)
        q2 = self.forward(fut, x=x2)
        x_sensitivity = float((q1 - q2).abs().max().item())

        fut_shared = fut.mean(dim=1, keepdim=True).expand_as(fut)
        q_sh = self.forward(fut_shared, x=x1)
        shared_action_spread = float((q_sh.max(dim=1).values - q_sh.min(dim=1).values).abs().max().item())
        direct_action_spread = float((q1.max(dim=1).values - q1.min(dim=1).values).abs().max().item())
        if was_training:
            self.train()
        assert x_sensitivity == 0.0, f"SHORTCUT DETECTED! x_sensitivity={x_sensitivity}"
        assert shared_action_spread < 1e-6, f"SHARED LEAK DETECTED! shared_action_spread={shared_action_spread}"
        return {
            "x_sensitivity": x_sensitivity,
            "shared_action_spread": shared_action_spread,
            "direct_action_spread": direct_action_spread,
        }


class VisualModalityAdapter:
    """Applies strict visual modality transformations for Table 2 Visual Causality Ablations."""

    VALID_MODES = ("causal_17f", "single_frame_rgb", "no_vision", "masked_vision", "shuffled_vision")

    @staticmethod
    def transform_rgb_frames(frames_17: torch.Tensor, mode: str, seed: int = 20261227) -> torch.Tensor:
        """Transform raw 17-frame RGB sequence [17, C, H, W] or [17, H, W, C] before VAE encoding."""
        assert mode in VisualModalityAdapter.VALID_MODES, f"Unknown vision mode: {mode}"
        assert frames_17.shape[0] == 17, f"Expected 17 frames, got {frames_17.shape}"
        if mode == "causal_17f":
            return frames_17
        if mode == "single_frame_rgb":
            # Replicate strictly the latest single frame I_t (destroys temporal motion / optical flow)
            return frames_17[-1:].expand_as(frames_17).contiguous()
        if mode in ("no_vision", "masked_vision"):
            return torch.zeros_like(frames_17)
        if mode == "shuffled_vision":
            g = torch.Generator(device="cpu").manual_seed(int(seed))
            perm = torch.randperm(17, generator=g)
            # Guarantee non-identity permutation
            if torch.equal(perm, torch.arange(17)):
                perm = torch.flip(perm, dims=[0])
            return frames_17[perm.to(frames_17.device)].contiguous()
        raise AssertionError("unreachable")

    @staticmethod
    def transform_prefix_latent(
        t0_single: torch.Tensor,
        hist17_latent: Optional[torch.Tensor],
        mode: str,
        seed: int = 20261227,
    ) -> torch.Tensor:
        """Select/transform Wan-VAE prefix latent [..., 48, 1, 8, 16] for training or test-time intervention."""
        assert mode in VisualModalityAdapter.VALID_MODES, f"Unknown vision mode: {mode}"
        if mode == "causal_17f":
            return hist17_latent if hist17_latent is not None else t0_single
        if mode == "single_frame_rgb":
            return t0_single
        if mode in ("no_vision", "masked_vision"):
            base = hist17_latent if hist17_latent is not None else t0_single
            return torch.zeros_like(base)
        if mode == "shuffled_vision":
            # Deterministic cross-batch or spatial-patch permutation when only compressed latent is cached
            base = (hist17_latent if hist17_latent is not None else t0_single).clone()
            g = torch.Generator(device="cpu").manual_seed(int(seed))
            if base.ndim >= 5 and base.shape[0] > 1:
                perm = torch.randperm(base.shape[0], generator=g)
                if torch.equal(perm, torch.arange(base.shape[0])):
                    perm = torch.roll(perm, shifts=1, dims=0)
                return base[perm.to(base.device)].contiguous()
            # Single-item inference: permute spatial 8x16 tokens deterministically
            flat = base.reshape(*base.shape[:-2], -1)
            perm = torch.randperm(flat.shape[-1], generator=g).to(base.device)
            return flat[..., perm].reshape_as(base).contiguous()
        raise AssertionError("unreachable")


class BCModelFreePolicy(nn.Module):
    """Behavior Cloning + Model-Free Q-Critic baseline (NO world-model future rollout).

    Reads identical 20D onboard telemetry + current visual embedding + candidate action features `x [N, A, x_dim]`
    and predicts:
      - `q_value`: calibrated expected return utility in (0, 1) (trained with BCE + MSE + CQL conservative penalty)
      - `bc_logits`: behavior cloning action preference logits
    """

    def __init__(self, x_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.config = {"x_dim": int(x_dim), "hidden": int(hidden)}
        self.encoder = nn.Sequential(
            nn.LayerNorm(x_dim),
            nn.Linear(x_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.q_head = nn.Linear(hidden, 1)
        self.bc_head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        assert x.ndim == 3 and x.shape[-1] == self.config["x_dim"], f"Expected [N,A,{self.config['x_dim']}], got {x.shape}"
        h = self.encoder(x)
        q_prob = self.q_head(h).squeeze(-1).sigmoid()
        bc_logits = self.bc_head(h).squeeze(-1)
        return q_prob, bc_logits

    def score(self, x: torch.Tensor, alpha_bc: float = 0.25) -> torch.Tensor:
        q_prob, bc_logits = self.forward(x)
        bc_prob = bc_logits.sigmoid()
        return (1.0 - alpha_bc) * q_prob + alpha_bc * bc_prob


def safety_gated_rank_loss(q: torch.Tensor, actual: torch.Tensor, scale: float = 16.0) -> Tuple[torch.Tensor, float]:
    """Pairwise Bradley-Terry ranking loss with 2.4x safety-crossing weight & unsafe ceiling penalty."""
    da = actual[:, 0] - actual[:, 1]
    dq = q[:, 0] - q[:, 1]
    valid = da.abs() > 1e-4
    unsafe_mask = actual <= 0.01
    unsafe_cap = F.relu(q[unsafe_mask] - 0.05).square().mean() if torch.any(unsafe_mask) else q.new_tensor(0.0)
    if not torch.any(valid):
        return 3.0 * unsafe_cap, 0.5

    sign = torch.sign(da[valid])
    raw_bt = F.softplus(-scale * sign * dq[valid])
    u0, u1 = actual[:, 0] <= 0.01, actual[:, 1] <= 0.01
    s0, s1 = actual[:, 0] > 0.05, actual[:, 1] > 0.05
    cross_safe = ((u0 & s1) | (u1 & s0))[valid]
    weights = torch.where(cross_safe, torch.full_like(raw_bt, 2.4), torch.ones_like(raw_bt))
    bt_loss = (raw_bt * weights).mean()
    margin_pen = (
        F.relu(0.16 - sign[cross_safe] * dq[valid][cross_safe]).square().mean()
        if torch.any(cross_safe)
        else q.new_tensor(0.0)
    )
    loss = bt_loss + 1.8 * margin_pen + 3.0 * unsafe_cap
    acc = float(((dq[valid] * da[valid]) > 0).float().mean().item())
    return loss, acc


def action_contrastive_latent_loss(
    pred_fut_diff: torch.Tensor,
    gt_fut_diff: torch.Tensor,
    min_ratio: float = 0.65,
) -> Dict[str, torch.Tensor]:
    """Action-Contrastive loss pushing denoised future latents apart along true action-difference direction."""
    cos_loss = 1.0 - F.cosine_similarity(pred_fut_diff.flatten(1), gt_fut_diff.flatten(1), dim=1).mean()
    rel_mse = (
        (pred_fut_diff - gt_fut_diff).square().flatten(1).mean(1)
        / gt_fut_diff.square().flatten(1).mean(1).clamp_min(0.01)
    ).mean()
    dv_norm = pred_fut_diff.flatten(1).norm(dim=1)
    dg_norm = gt_fut_diff.flatten(1).norm(dim=1).clamp_min(1e-3)
    mag_hinge = F.relu(min_ratio - dv_norm / dg_norm).square().mean()
    return {"cos": cos_loss, "rel_mse": rel_mse, "hinge": mag_hinge}


def variance_calibration_loss(q: torch.Tensor, actual: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Calibrated BCE + MSE + Pairwise Difference Variance loss targeting deploy59 LCB > 0."""
    bce = F.binary_cross_entropy(q.clamp(1e-5, 1.0 - 1e-5), actual.clamp(0.0, 1.0))
    cal_mse = F.mse_loss(q, actual)
    r_err = actual - q
    e_diff = r_err[:, 0] - r_err[:, 1]
    if e_diff.numel() >= 2:
        pair_var = 0.5 * (e_diff[0] - e_diff[1]).square()
    else:
        pair_var = e_diff.square().mean()
    return {"bce": bce, "cal_mse": cal_mse, "pair_var": pair_var}


def aux_risk_supervision_loss(
    risk_vec: torch.Tensor,
    target_risk: Optional[torch.Tensor],
) -> torch.Tensor:
    """Supervise [q_std_norm (Huber), overload_prob (BCE), low_soc_prob (BCE), bundle_tip_prob (BCE)]."""
    if target_risk is None:
        return risk_vec.new_tensor(0.0)
    # risk_vec: [..., 4], target_risk: [..., 4]
    pred = risk_vec.reshape(-1, 4)
    tgt = target_risk.reshape(-1, 4).to(pred.device, dtype=pred.dtype)
    q_std_loss = F.smooth_l1_loss(pred[:, 0], tgt[:, 0])
    cls_loss = F.binary_cross_entropy_with_logits(pred[:, 1:], tgt[:, 1:].clamp(0.0, 1.0))
    return q_std_loss + cls_loss
