"""Shared helpers for E21: official OpenWAM FDM pipeline loading, Wan VAE encode/decode,
UAV action adapter, canonical h_i/a_ij/y_ij feature extraction, and ReturnHead.
All official model components are imported read-only from /work/paper/out/deps/open_wam.
"""
import json, math, os, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

VTA_CFG = '/work/paper/upstream/assets/vta/resolved_config.yaml'
PRETRAIN = '/work/paper/upstream/assets/pretrain/model_state.pt'
VTA = '/work/paper/upstream/assets/vta/model_state.pt'
VAE_DIR = '/work/paper/upstream/assets/front/vae'
WEIGHT_SHAPES = '/work/paper/out/release/weight_shapes.json'
FDM_CFG = '/out/release/fdm_libero_condition.yaml'
ACT = [[72, 0], [72, -30], [72, 30], [54, 0], [72, 0]]
TAU_SWAP_S = 90.0
ACTION_DIM = 7
ACTION_HORIZON = 16
STATE_DIM = 8


def ensure_fdm_config():
    import yaml
    p = Path(FDM_CFG)
    if p.exists():
        return p
    src = Path('/work/paper/out/release/fdm_structure_only.yaml')
    raw = yaml.safe_load(src.read_text())
    raw['backbone'].update(load_wan_vae_frontend=False, load_text_conditioning=False,
                           runtime_backbone_artifact_path=None, load_reference_core_weights=False,
                           train_attn_mode='torch', infer_attn_mode='torch')
    raw['trainer'].update(accelerator='gpu', devices=1, precision='bf16-mixed')
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(raw, sort_keys=False))
    return p


def reinit_action_expert_from_pretrain_visual(pipe):
    """Run official video_weight_interpolate action-expert init AFTER official visual weights are loaded.
    The factory normally does this during attach when load_reference_core_weights=True; we load the
    released OpenWAM-Pretraining state dict manually, so repeat the official initializer here."""
    from open_wam.models.action_decoders.video_conditioned_expert import (
        init_conditioned_action_expert_from_video_core,
    )
    core = pipe.visual_tower.core
    ae = pipe.policy_variant.action_expert
    if getattr(core, '_execution_blocks', None) is None:
        raise RuntimeError('visual core execution blocks not bound')
    # temporarily expose execution views for official initializer (ownership stays in packed_block_stack)
    saved_v = core.blocks
    saved_a = ae.blocks
    core.blocks = nn.ModuleList(core.execution_blocks)
    ae.blocks = nn.ModuleList(ae.execution_blocks)
    try:
        init_conditioned_action_expert_from_video_core(
            action_expert=ae, video_core=core, mode=str(pipe.policy_variant.config.action_expert_init_mode))
    finally:
        core.blocks = saved_v
        ae.blocks = saved_a
    pipe.policy_variant._action_expert_initialized = True


def load_pretrain_visual_into(pipe):
    shapes = json.loads(Path(WEIGHT_SHAPES).read_text())
    aliases = shapes['pretrain_to_fdm_visual']['aliases']
    sd = torch.load(PRETRAIN, map_location='cpu', mmap=True, weights_only=True)
    from open_wam.runtime.checkpoints import normalize_checkpoint_state_dict
    sd = normalize_checkpoint_state_dict(sd)
    target = pipe.state_dict()
    loaded = 0; params = 0; missing = []; mismatch = []
    with torch.no_grad():
        for dst, src in aliases.items():
            if dst not in target or src not in sd:
                missing.append(dst); continue
            if tuple(target[dst].shape) != tuple(sd[src].shape):
                mismatch.append(dst); continue
            target[dst].copy_(sd[src].to(device=target[dst].device, dtype=target[dst].dtype))
            loaded += 1; params += target[dst].numel()
    return dict(loaded_tensors=loaded, total_aliases=len(aliases), loaded_params=params,
                missing=missing[:10], mismatch=mismatch[:10])


def build_fdm(device='cuda:0', dtype=torch.bfloat16, load_pretrain=True, reinit_action=True,
              ckpt=None, eval_mode=True):
    from open_wam.configs import load_experiment_config
    from open_wam.pipelines import build_variant_pipeline_from_config
    cfg_path = ensure_fdm_config()
    cfg = load_experiment_config(cfg_path)
    pipe = build_variant_pipeline_from_config(cfg)
    if load_pretrain:
        rep = load_pretrain_visual_into(pipe)
        if reinit_action:
            reinit_action_expert_from_pretrain_visual(pipe)
    if ckpt is not None:
        state = torch.load(ckpt, map_location='cpu', weights_only=True)
        pipe.load_state_dict(state, strict=False)
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    pipe = pipe.to(device=device, dtype=dtype)
    if eval_mode:
        pipe.eval().requires_grad_(False)
    return pipe, cfg


class OfficialWanVAE:
    def __init__(self, device='cuda:0', dtype=torch.bfloat16):
        from diffusers import AutoencoderKLWan
        self.device = torch.device(device); self.dtype = dtype
        self.vae = AutoencoderKLWan.from_pretrained(VAE_DIR, torch_dtype=dtype).to(device=self.device, dtype=dtype).eval()
        self.vae.requires_grad_(False)
        self.mean = torch.tensor(self.vae.config.latents_mean, device=self.device).view(1, -1, 1, 1, 1)
        self.std = torch.tensor(self.vae.config.latents_std, device=self.device).view(1, -1, 1, 1, 1)

    @torch.no_grad()
    def encode(self, frames01):
        """frames01: tensor/list [B,T,H,W,3] or [T,H,W,3] in [0,1] -> normalized latents [B,48,Tl,Hl,Wl]."""
        if not torch.is_tensor(frames01):
            x = torch.as_tensor(frames01, dtype=torch.float32)
        else:
            x = frames01.float()
        if x.ndim == 4: x = x.unsqueeze(0)
        x = x.permute(0, 4, 1, 2, 3)  # B,C,T,H,W
        x = (x * 2.0 - 1.0).to(device=self.device, dtype=self.dtype)
        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False):
            lat = self.vae.encode(x).latent_dist.mode()
        lat = (lat.float() - self.mean) * (1.0 / self.std)
        return lat.to(dtype=self.dtype)

    @torch.no_grad()
    def encode_singles(self, batch_frames01):
        """batch_frames01 [B,H,W,3] -> latents [B,48,1,Hl,Wl] using single-frame clips."""
        if not torch.is_tensor(batch_frames01):
            x = torch.as_tensor(batch_frames01, dtype=torch.float32)
        else:
            x = batch_frames01.float()
        x = x.unsqueeze(1)  # B,T=1,H,W,C
        return self.encode(x)

    @torch.no_grad()
    def decode(self, latents):
        """normalized latents [B,48,T,H,W] -> videos [B,T,H,W,3] float32 in [0,1]."""
        lat = latents.to(device=self.device, dtype=self.dtype).float()
        lat = lat * self.std + self.mean
        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False):
            out = self.vae.decode(lat.to(dtype=self.dtype)).sample
        out = out.float().clamp(-1, 1)
        out = ((out + 1.0) * 0.5).clamp(0, 1)
        return out.permute(0, 2, 3, 4, 1).contiguous()


def _latest_obs(ctx):
    s = np.asarray(ctx['sample'], dtype=float)
    last = s[-1]
    wind = last[1:4]; pos = last[5:8]; vel = last[8:11]
    return dict(wind=wind, pos=pos, vel=vel, swing=float(last[11]), clearance=float(last[12]),
                tension=float(last[13]), payload_now=float(last[14]))


def action_condition(action, ctx, horizon=ACTION_HORIZON):
    """UAV action adapter -> clean OpenWAM model-space action tensor [horizon, 7].
    Uses only decision-time observations (ctx['sample'], ctx[...]) and candidate semantics A0-A4.
    dims: 0 forward ref vel/12, 1 lateral ref vel/3, 2 vertical ref vel/2,
          3 yaw-rate cmd/0.1 rad/s, 4 payload kg/72, 5 horizon phase (2f-1),
          6 swap flag (2*swap-1). Reference relative trajectory is the integral of dims 0-3.
    """
    a = int(action)
    o = _latest_obs(ctx)
    speed_xy = float(np.linalg.norm(o['vel'][:2]))
    v_xy = speed_xy if speed_xy > 1.5 else 6.0
    v_xy = float(np.clip(v_xy, 4.0, 12.0))
    if a == 4:
        kg = float(ctx.get('last_kg', o['payload_now']))
        offset = 0.0; swap = 1.0; dur = TAU_SWAP_S; vx = 0.0
    else:
        kg, offset = ACT[a]
        swap = 0.0; dur = max(20.0, float(ctx.get('last_s', 100.0))); vx = v_xy
    vec = np.zeros((horizon, ACTION_DIM), dtype=np.float32)
    for k in range(horizon):
        f = (k + 1.0) / horizon
        if a == 4:
            vx_k = 0.0; vy_k = 0.0; vz_k = 0.0; yaw_k = 0.0
        else:
            vx_k = vx
            vy_k = (offset / 30.0) * 2.0 * math.sin(math.pi * f)
            vz_k = 0.0
            yaw_k = (offset / 30.0) * 0.08 * math.cos(math.pi * f)
        vec[k] = [vx_k / 12.0, vy_k / 3.0, vz_k / 2.0, yaw_k / 0.1,
                  float(kg) / 72.0, 2.0 * f - 1.0, 2.0 * swap - 1.0]
    meta = dict(action=a, duration_s=dur, offset_m=offset, payload_kg=float(kg), swap=swap,
                start_pos=o['pos'].tolist(), start_vel=o['vel'].tolist(), wind=o['wind'].tolist(),
                start_swing=o['swing'], start_clearance=o['clearance'], nominal_vxy=v_xy)
    return vec, meta


def proprio8(ctx):
    """Official state_dim=8 UAV proprioception adapter (decision-time only)."""
    o = _latest_obs(ctx)
    wind_mag = float(np.linalg.norm(o['wind']))
    speed = float(np.linalg.norm(o['vel']))
    soc = float(ctx.get('soc', 50.0))
    kg = float(ctx.get('last_kg', o['payload_now']))
    swing = float(ctx.get('swing', o['swing']))
    clr = float(o['clearance'])
    lap = float(ctx.get('lap', 0))
    head = float(ctx.get('headroom', 1.0))
    vec = np.array([soc / 100.0, kg / 72.0, swing / 25.0, speed / 12.0, clr / 50.0,
                    wind_mag / 3.0, float(np.clip(lap / 6.0, 0, 1)), float(np.clip(head, 0, 2.0))],
                   dtype=np.float32)
    return vec


def action_batch_conditions(actions, ctx, horizon=ACTION_HORIZON):
    arrs = []
    for a in actions:
        v, _ = action_condition(a, ctx, horizon)
        arrs.append(v)
    return np.stack(arrs, axis=0)


def pool_official_latents(pipe, latents):
    """Use official frontend token_embed to pool latent frames -> [B,3072] token mean."""
    # latents [B,48,T,H,W]
    front = pipe.visual_tower.frontend
    B, C, T, H, W = latents.shape
    x = latents.permute(0, 2, 1, 3, 4).reshape(B * T, C, 1, H, W)
    tokens, grid = front.tokenize_video_latents(x)
    # tokens [B*T, Ntok, D]
    pooled = tokens.mean(dim=1).reshape(B, T, -1).mean(dim=1)
    return pooled.float(), int(tokens.shape[1])


def pool_official_latents_frames(pipe, latents):
    """Official frontend token_embed per generated latent frame -> [B,T,3072]."""
    front = pipe.visual_tower.frontend
    B, C, T, H, W = latents.shape
    x = latents.permute(0, 2, 1, 3, 4).reshape(B * T, C, 1, H, W)
    tokens, grid = front.tokenize_video_latents(x)  # [B*T,Ntok,D]
    per_frame = tokens.mean(dim=1).reshape(B, T, -1)
    return per_frame.float(), int(tokens.shape[1])


def load_vta_into_fdm(pipe):
    from open_wam.runtime.checkpoints import normalize_checkpoint_state_dict
    sd = normalize_checkpoint_state_dict(torch.load(VTA, map_location='cpu', mmap=True, weights_only=True))
    target = pipe.state_dict()
    missing = [k for k in target if k not in sd]
    extra = [k for k in sd if k not in target]
    mismatch = [k for k in target if k in sd and tuple(target[k].shape) != tuple(sd[k].shape)]
    with torch.no_grad():
        for k in target:
            if k in sd and tuple(target[k].shape) == tuple(sd[k].shape):
                target[k].copy_(sd[k].to(device=target[k].device, dtype=target[k].dtype))
    return dict(missing=missing[:10], extra=extra[:10], mismatch=mismatch[:10],
                n_missing=len(missing), n_extra=len(extra), n_mismatch=len(mismatch))


def apply_trainable_state(pipe, ckpt_path):
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    state = ck.get('state', ck.get('delta'))
    if state is None:
        raise ValueError('checkpoint has no state/delta')
    tgt = pipe.state_dict()
    loaded = 0; missing = []
    with torch.no_grad():
        for k, v in state.items():
            if k not in tgt:
                missing.append(k); continue
            tgt[k].copy_(v.to(device=tgt[k].device, dtype=tgt[k].dtype))
            loaded += 1
    return dict(loaded=loaded, missing=missing[:10], meta=ck.get('meta', {}))


@torch.no_grad()
def fdm_predict_latents(pipe, t0_latents, state8, action_chunks, seed=20261221,
                        frames=4, batch_size=1, dtype=torch.bfloat16, device='cuda:0',
                        initial_video_noise=None, return_frames=False):
    """Run official FDM forward_infer_step_from_latents (action-conditioned video).
    t0_latents [B0,48,1,8,16] (one per history) or [1,48,1,8,16] for single;
    state8 [B0,8] or [B0*K,8] matching actions; action_chunks [N,16,7].
    Returns future latents [N,48,4,8,16] (float32 CPU) and pooled y tokens [N,3072].
    Same initial video noise is used across actions of a history when seeded per group.
    """
    from open_wam.models.policy_variants import PolicyInferContext
    from open_wam.models.common.dynamics_contracts import DynamicsRolloutRequest
    N = action_chunks.shape[0]
    if torch.is_tensor(t0_latents):
        t0_all = t0_latents.float().cpu()
    else:
        t0_all = torch.as_tensor(t0_latents).float()
    st_all = torch.as_tensor(state8).float()
    if st_all.ndim == 1: st_all = st_all[None]
    outs = []; ys = []
    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        act = torch.as_tensor(action_chunks[start:end]).to(device=device, dtype=dtype)
        st = st_all[start:end].to(device=device, dtype=dtype)
        if t0_all.shape[0] == 1:
            t0 = t0_all.expand(end - start, -1, -1, -1, -1).to(device=device, dtype=dtype)
        else:
            t0 = t0_all[start:end].to(device=device, dtype=dtype)
        noise = None
        if initial_video_noise is not None:
            nv = torch.as_tensor(initial_video_noise)
            if nv.ndim == 4:
                nv = nv[None].expand(end - start, -1, -1, -1, -1)
            elif nv.ndim == 5 and nv.shape[0] == 1:
                nv = nv.expand(end - start, -1, -1, -1, -1)
            elif nv.ndim == 5 and nv.shape[0] == N:
                nv = nv[start:end]
            else:
                raise ValueError(f'initial_video_noise shape {tuple(nv.shape)} incompatible N={N}')
            noise = nv.to(device=device, dtype=dtype)
        ctx = PolicyInferContext(
            state=st,
            dynamics=DynamicsRolloutRequest(objective='action_conditioned_video', clean_action=act,
                                            frame_chunk_size=frames),
            sample_seed=int(seed), task_text=tuple([None] * (end - start)),
            initial_video_noise=noise,
        )
        torch.manual_seed(int(seed))
        out = pipe.forward_infer_step_from_latents(t0, ctx)
        fut = out.policy_output.generated_video.latents.detach().float()
        outs.append(fut.cpu())
        yf, ntok = pool_official_latents_frames(pipe, fut)
        ys.append(yf.cpu())
    y_frames = torch.cat(ys, 0)  # [N,Tf,3072]
    y_pooled = y_frames.mean(1)
    info = dict(tokens_per_frame=ntok, frames=int(y_frames.shape[1]))
    if return_frames:
        info['y_frames'] = y_frames
    return torch.cat(outs, 0), y_pooled, info


class OpenWAMReturnHead(nn.Module):
    """Eq.22 bounded return head: r=sigmoid(w^T GELU(W[h;a;y]+b)+b0).
    h: pooled history tokens + UAV proprio (3072+8), a: projected normalized action chunk,
    y: pooled imagined future OpenWAM tokens (3072).
    """
    def __init__(self, visual_dim=3072, state_dim=8, action_dim=112, action_feat=256, hidden=256):
        super().__init__()
        self.register_buffer('action_proj', torch.zeros(action_dim, action_feat))
        self.proj_a = nn.Linear(action_dim, action_feat)
        in_dim = visual_dim + state_dim + action_feat + visual_dim
        self.W = nn.Linear(in_dim, hidden)
        self.w = nn.Linear(hidden, 1)
        self.b0 = nn.Parameter(torch.zeros(1))

    def forward(self, h_visual, proprio, action_chunk, y_visual, future_override=None):
        B = h_visual.shape[0]
        a = action_chunk.reshape(B, -1).float()
        af = F.gelu(self.proj_a(a))
        y = y_visual if future_override is None else future_override
        x = torch.cat([h_visual.float(), proprio.float(), af, y.float()], dim=-1)
        z = F.gelu(self.W(x))
        logit = self.w(z).squeeze(-1) + self.b0
        return torch.sigmoid(logit)


class DirectCritic(nn.Module):
    """Equal-capacity direct critic: replaces future tokens with a learned history/action feature of same width."""
    def __init__(self, visual_dim=3072, state_dim=8, action_dim=112, action_feat=256, hidden=256):
        super().__init__()
        self.proj_a = nn.Linear(action_dim, action_feat)
        self.proj_future = nn.Linear(visual_dim + state_dim + action_feat, visual_dim)
        in_dim = visual_dim + state_dim + action_feat + visual_dim
        self.W = nn.Linear(in_dim, hidden)
        self.w = nn.Linear(hidden, 1)
        self.b0 = nn.Parameter(torch.zeros(1))

    def forward(self, h_visual, proprio, action_chunk, y_visual=None):
        B = h_visual.shape[0]
        a = action_chunk.reshape(B, -1).float()
        af = F.gelu(self.proj_a(a))
        base = torch.cat([h_visual.float(), proprio.float(), af], dim=-1)
        f = F.gelu(self.proj_future(base))
        x = torch.cat([base, f], dim=-1)
        z = F.gelu(self.W(x))
        return torch.sigmoid(self.w(z).squeeze(-1) + self.b0)


class Selector(nn.Module):
    """Eq.24 selector: masked softmax over candidates from [h_feat; skill embedding; proprio]."""
    def __init__(self, feat_dim, n_actions=5, hidden=64, skill_dim=8):
        super().__init__()
        self.skill = nn.Embedding(n_actions, skill_dim)
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim + skill_dim, hidden), nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, feat, mask, n_actions=5):
        # feat [B,F], mask [B,5] bool
        B = feat.shape[0]
        f = feat[:, None, :].expand(-1, n_actions, -1)
        e = self.skill.weight[None, :, :].expand(B, -1, -1)
        z = self.mlp(torch.cat([f, e], dim=-1)).squeeze(-1)
        z = z.masked_fill(~mask, -1e9)
        return torch.softmax(z, dim=-1)


def masked_kl(student_probs, target_probs, weight, mask):
    eps = 1e-12
    lp = torch.log(student_probs.clamp_min(eps))
    lt = torch.log(target_probs.clamp_min(eps))
    kl = (target_probs * (lt - lp)).sum(-1)
    w = weight * mask.float().sum(-1).clamp_min(1.0)  # target already zero on infeasible
    return (kl * weight).sum() / weight.sum().clamp_min(eps)


def comparison_variance_loss(q, M, v, indices, z, extra_draws=None):
    """Eq.23-style comparison variance penalty on paired atoms.
    q: [B] probabilities; M: [A,B,N] atom design; v: [B] atom coefficients; indices [S,2]; z [S,2].
    Uses E[(v^T (z - p)?)] proxy: variance of realized pair differences weighted by design."""
    # placeholder simple quadratic proxy used only when training heads; actual Eq23 study implemented in analysis
    sel = q[indices]  # [S,2]
    pred = torch.einsum('abn,sbn->sa', M, torch.stack([q[indices[:,0]], q[indices[:,1]]],1)) if False else sel
    diff = (sel[:, 0] - sel[:, 1])
    return (diff ** 2).mean()
