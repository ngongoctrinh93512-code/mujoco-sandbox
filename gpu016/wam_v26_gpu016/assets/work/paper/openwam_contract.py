"""Offline numerical smoke test for Swap-WAM Fig. 3 / Appendix E.

Runs OpenWAM 0.2.0's actual public tiny video-then-action policy plus a
separate action-conditioned video model, then exercises the local heads.
Only the observed t0 is passed to inference. No learned weights, dataset,
physical controls, policy improvement, or benchmark performance are implied.

python openwam_contract.py --device cuda:0 --output /out/openwam_contract.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from importlib.metadata import version
from pathlib import Path

import torch
from torch.nn import functional as F
import yaml

from open_wam.configs import (load_experiment_config,
                              resolve_experiment_config_reference)
from open_wam.data.synthetic import build_synthetic_batch
from open_wam.models.common.dynamics_contracts import DynamicsRolloutRequest
from open_wam.models.policy_variants import PolicyInferContext
from open_wam.pipelines import build_variant_pipeline_from_config

if __package__:
    from . import heads
else:
    import heads

TINY = "configs/examples/public_tiny_synthetic_contract.yaml"
OBJECTIVE = "action_conditioned_video"


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def configs():
    """Parse both configs through OpenWAM, without modifying packaged YAML."""
    src = Path(resolve_experiment_config_reference(TINY))
    vta = load_experiment_config(src)
    raw = yaml.safe_load(src.read_text())
    require(raw["data"]["dataset_type"] == "synthetic_multiview" and
            raw["policy_variant"]["program"] == "video_then_action" and
            raw["backbone"]["num_layers"] == 1, "Expected public synthetic tiny VTA.")
    # OpenWAM's fixed FDM contract requires a matching latent route. The probe
    # supplies its clean condition tensor in memory and never opens a CF dataset.
    edits = {
        "policy_variant": {"program": "forward_dynamics"},
        "trainer": {"batch_adapter": "latents"},
        "data": {
            "sample_construction": {"sample_order_mode": "replacement",
                                    "sample_weight_mode": "uniform"},
            "dynamics_routing": {"routes": [{"source": "counterfactual_dynamics",
                                             "mode": OBJECTIVE, "weight": 1.0}]},
        },
        "training": {"enabled_objectives": ["action", "latent"]},
    }
    for section, values in edits.items():
        raw[section].update(values)
    with tempfile.TemporaryDirectory(prefix="swapwam_tiny_") as tmp:
        path = Path(tmp) / "tiny_fdm.yaml"
        path.write_text(yaml.safe_dump(raw))
        fdm = load_experiment_config(path)
    return vta, fdm, edits, hashlib.sha256(src.read_bytes()).hexdigest()


def variants(ref):
    """Shared edits in synthetic coordinates. The last channel stays fixed."""
    reduced = ref.clone()
    reduced[..., :3] *= .75
    delta = torch.zeros_like(ref)
    delta[..., 1] = .25 / ref.shape[1]
    return torch.stack([ref, reduced, ref - delta, ref + delta], dim=1)


def predict(fdm, t0, state, action, seed, frames):
    # A fresh state and common video noise for all edits of one reference.
    # The explicit frame count covers the complete tiny action chunk.
    torch.manual_seed(seed)
    req = DynamicsRolloutRequest(objective=OBJECTIVE, clean_action=action,
                                 frame_chunk_size=frames)
    ctx = PolicyInferContext(state=state, dynamics=req, sample_seed=seed)
    out = fdm.forward_infer_step_from_latents(t0, ctx, infer_state=None)
    policy = out.policy_output
    aux = policy.aux
    require(aux["action_conditioning_mode"] == OBJECTIVE and
            aux["forced_clean_action_conditioning"] and
            aux["returned_action_source"] == "forced_action" and
            not aux["action_pred_executable"], "FDM did not use the specified actions.")
    require(torch.allclose(out.decoder_output.action_pred, action, atol=1e-5, rtol=1e-5),
            "Returned condition does not match the full supplied action chunk.")
    future = policy.generated_video.latents
    require(future.shape == (*t0.shape[:2], frames, *t0.shape[3:]) and
            torch.isfinite(future).all(), "FDM future has invalid shape or values.")
    return future


@torch.no_grad()
def sample(vta, fdm, config, device, seed):
    torch.manual_seed(seed)
    batch = build_synthetic_batch(config.data, 1)
    views = {k: v[:, :1].to(device) for k, v in batch.views.items()}
    state = batch.state.to(device)
    ctx = PolicyInferContext(state=state, sample_seed=seed, task_text=batch.task_text)
    out = vta.forward_infer_step(views, ctx)
    require(out.policy_output.aux["action_pred_executable"], "VTA did not propose an action.")
    ref = out.decoder_output.action_pred
    require(list(ref.shape) == [1, 2, 4] and torch.isfinite(ref).all(),
            "Unexpected action geometry for public tiny VTA.")
    actions = variants(ref)
    # Reuse only VTA's observed frontend encoding. Never take VTA's imagined
    # world as the prediction corresponding to a different edited action.
    t0 = out.visual_outputs.frontend.video_latents[:, :, -1:].contiguous()
    require(t0.shape[2] == 1 and torch.isfinite(t0).all(), "Invalid anchor latent.")
    obs = torch.cat([t0.mean((2, 3, 4)), state.flatten(1)], dim=1)
    x = torch.cat([obs[:, None].expand(-1, 4, -1), actions.flatten(2)], dim=2)
    frames = int(config.inference.frame_chunk_size)
    draws, deltas = [], []
    for draw in (0, 1):
        noise_seed = seed + 10 + draw
        branches = [predict(fdm, t0, state, a.contiguous(), noise_seed, frames)
                    for a in actions.unbind(1)]
        y = torch.stack(branches, 1)
        delta = (y[:, 1:] - y[:, :1]).abs().flatten(2).amax(-1)
        deltas.append(delta)
        draws.append(y.mean((-1, -2)).flatten(2))
        if draw == 0:
            same = predict(fdm, t0, state, ref, noise_seed, frames)
            same_error = (same - branches[0]).abs().max()
            require(torch.allclose(same, branches[0], atol=2e-5, rtol=2e-5),
                    "The same action and noise failed the repeatability check.")
    differences = torch.cat(deltas)
    require((differences > same_error + 1e-7).all(),
            "At least one edited action was indistinguishable from repeating the reference.")
    features = torch.stack(draws, 2)
    require(not torch.equal(features[:, :, 0], features[:, :, 1]), "Noise draw did not change.")
    detail = dict(reference_shape=list(ref.shape), observed_t0=list(t0.shape),
                  future_per_call=list(same.shape), repeat_max_abs=float(same_error),
                  edited_max_abs_by_draw=differences.cpu().tolist())
    return x, features, detail


def check_heads(x, future, seed):
    """Use synthetic supervision to exercise the graph, never evaluate a policy."""
    torch.manual_seed(seed)
    dims = (x.size(-1), future.size(-1))
    readout = heads.ReturnHead(*dims).to(x.device)
    direct = heads.DirectCritic(*dims).to(x.device)
    selector = heads.Selector(dims[0], x.size(1)).to(x.device)
    q = readout(x, future)
    averaged = torch.stack([readout(x, draw) for draw in future.unbind(2)]).mean(0)
    require(torch.allclose(q, averaged, atol=2e-6), "Eq. 22 does not average probabilities.")
    q0 = direct(x)
    mask = torch.ones_like(q, dtype=torch.bool)
    mask[-1, -1] = False
    probs = selector(x, mask)
    require((probs[~mask] == 0).all() and
            torch.allclose(probs.sum(1), torch.ones_like(probs[:, 0])),
            "Selector mask or normalization error.")
    # No terminal labels exist here. Exercise BCE, Eq. 23 and masked KL on
    # artificial targets only, without confounding shape checks with accuracy.
    labels = torch.tensor([[1., 1., 0., 1.], [0., 1., 0., 0.]], device=x.device)
    target = mask.float() / mask.float().sum(1, keepdim=True)
    M = x.new_zeros(3, 2, 4)
    M[0, 0, :2] = M[1, 1, :2] = x.new_tensor([1., -1.])
    M[2] = M[0] - M[1]
    indices = torch.randint(3, (16, 2), device=x.device)
    outcome = torch.randint(2, (16, 2, 2, 4), device=x.device).to(x)
    z = (M[indices] * outcome).sum((-2, -1))
    variance = heads.comparison_variance_loss(q, M, [.06, -.03, .01], [1/3]*3, indices, z)
    kl = heads.masked_kl(probs, target, mask)
    loss = (F.binary_cross_entropy(q[mask], labels[mask]) +
            F.binary_cross_entropy(q0[mask], labels[mask]) + kl + variance)
    require(torch.isfinite(loss), "Nonfinite loss.")
    loss.backward()
    norms = {}
    for mod in (readout, direct, selector):
        grads = [p.grad for p in mod.parameters()]
        require(all(g is not None and torch.isfinite(g).all() for g in grads),
                "Missing/nonfinite head gradient.")
        norm = float(torch.stack([g.square().sum() for g in grads]).sum().sqrt())
        require(norm > 0, "Zero gradient.")
        norms[type(mod).__name__] = norm
    return dict(grad_norms=norms, artificial_loss=float(loss.detach()),
                artificial_variance_loss=float(variance.detach()), masked_kl=float(kl.detach()),
                shape=list(q.shape), probability_average_checked=True, masked_choice_checked=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--output", "--output-json", type=Path)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        require(torch.cuda.is_available(), "CUDA requested but unavailable.")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    cfg, fcfg, edits, sha = configs()
    vta, fdm = [build_variant_pipeline_from_config(c).to(device).eval().requires_grad_(False)
                for c in (cfg, fcfg)]
    results = [sample(vta, fdm, cfg, device, args.seed + 100*i) for i in (1, 2)]
    x, f = [torch.cat([r[i] for r in results]) for i in (0, 1)]
    probe = check_heads(x, f, args.seed+1000)
    require(not any(p.grad is not None for model in (vta, fdm) for p in model.parameters()),
            "Gradients reached a frozen module.")
    result = dict(status="PASS", scope="Synthetic interface only, random tiny weights. No LIBERO or flight scores.",
                  torch=torch.__version__, openwam=version("openwam"), diffusers=version("diffusers"),
                  device=str(x.device), seed=args.seed, packaged_config=TINY,
                  tiny_sha256=sha, fdm_overrides=edits, histories=len(results),
                  vta_calls=len(results), fdm_calls_including_repeats=9*len(results),
                  skills=["reference", "reduced", "negative_offset", "positive_offset"],
                  imagined_draws=2, inputs=list(x.shape), imagined_features=list(f.shape),
                  frozen_parameters={n:sum(p.numel() for p in m.parameters())
                                     for n,m in [("vta",vta),("fdm",fdm)]},
                  branches=[r[2] for r in results], heads=probe)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text+"\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
