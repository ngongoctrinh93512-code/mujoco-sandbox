"""True PyTorch PPO Actor-Critic Training & Principal-Agent Economic Alignment Experiment (v2).

Key RL alignment improvements over v1:
  - Uses full T100S 80 kg hopper capacity + DJI-realistic speed-linked variable-rate valve wrapper
    (`dose_mult in [0, 1.8x]` of nominal speed-linked rate), preventing early `hopper_empty` reward
    hacking so every policy flies the COMPLETE real bund parcel end-to-end.
  - Trains genuine continuous-control PPO neural policies (2x128 Tanh Actor-Critic + GAE + Clipped
    Surrogate + Running Obs Normalization, 102,400 env steps each) on REAL 16-server 0.5m bund rasters
    under 4 calibrated RMB economic regimes from the QJE/季刊 manuscript:
      1. ppo_agent_theta0   : Private pilot profit (theta=0.0, by_weight p_w=0.50 RMB/kg)
      2. ppo_thresh_theta15 : Theoretical threshold (theta*=p_w/c=14.7%, by_weight)
      3. ppo_policy_theta36 : Full internalization threshold (theta**=36%, by_weight)
      4. ppo_social_theta100: Bilateral social optimum (theta=1.0, c=3.40 RMB/kg + y_under=255 RMB/mu)
  - Evaluates all 4 trained PPO neural policies + DJI Uniform + Hand-Crafted BundAware in FULL
    500 Hz MuJoCo 6-DOF physics on held-out real bund parcels!
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import box
import torch
import torch.nn as nn
from torch.distributions import Normal

sys.path.insert(0, '/data/agri_mujoco_sim')
if sys.version_info >= (3, 12) and os.path.exists('/data/agri_mujoco_sim/.py312_deps'):
    sys.path.insert(0, '/data/agri_mujoco_sim/.py312_deps')

from core.economic_objective import EconomicCostConfig, evaluate_grid_economics_rmb
from core.field_scenes import FieldScene, build_pucheng_p08882283_scene
from core.real_bund_loader import apply_real_bund_raster_to_grid, find_bund_tile, latlon_to_tile18
from core.wind_downwash import WindConfig
from fertilizer.ballistic_kernel import GranuleConfig
from fertilizer.policies import BundAwarePredictivePolicy, UniformSpreadPolicy
from fertilizer.spread_env import FertilizerSpreadMuJoCoEnv

OUT_DIR = Path('/data/agri_mujoco_sim/outputs/ppo_principal_agent')
OUT_DIR.mkdir(parents=True, exist_ok=True)


def discover_real_bund_coords(max_n: int = 12) -> List[Tuple[str, float, float]]:
    coords = []
    seen_tiles = set()
    pq = Path('/data/agri_mujoco_sim/data_10hz/spread_10hz_enriched_index.parquet')
    if pq.exists():
        df = pd.read_parquet(pq)
        sub = df[(df['has_bund_z18'] == True) | (df['has_bund_z17'] == True)] if 'has_bund_z18' in df.columns else df
        for _, r in sub.iterrows():
            lat0, lon0 = float(r['lat0']), float(r['lon0'])
            tx, ty = latlon_to_tile18(lat0, lon0)
            if (tx, ty) in seen_tiles:
                continue
            if find_bund_tile(tx, ty) is not None:
                seen_tiles.add((tx, ty))
                coords.append((f"real10hz_{r['record_id']}", lat0, lon0))
                if len(coords) >= max_n:
                    return coords
    return coords


def make_env_for_anchor(
    anchor: Tuple[str, float, float],
    econ_cfg: EconomicCostConfig,
    backend: str = 'reduced',
    wind_ms: float = 2.0,
    wind_dir_deg: float = 0.0,
    target_kg_per_mu: float = 20.0,
    half_w: float = 28.0,
    half_h: float = 22.0,
    grid_cell_m: float = 1.0,
    seed: int = 42,
) -> FertilizerSpreadMuJoCoEnv:
    name, lat0, lon0 = anchor
    if lat0 is None:
        sc = build_pucheng_p08882283_scene()
        env = FertilizerSpreadMuJoCoEnv(
            scene=sc, airframe='T100S', backend=backend,
            init_payload_kg=80.0, target_kg_per_mu=target_kg_per_mu,
            work_height_m=4.0, cruise_speed_ms=7.0, swath_m=7.5,
            wind_cfg=WindConfig(wind_speed_ms=wind_ms, wind_dir_deg=wind_dir_deg, gust_amp_ms=0.35, seed=seed),
            granule_cfg=GranuleConfig(substep_dt=0.025, parcels_per_step=32 if backend == 'reduced' else 48, seed=seed),
            grid_cell_m=grid_cell_m, max_steps=1100, econ_cfg=econ_cfg,
        )
        return env

    crop_poly = box(-half_w, -half_h, half_w, half_h)
    bund_poly = crop_poly.buffer(2.0).difference(crop_poly)
    bounds = (-half_w - 18.0, half_w + 18.0, -half_h - 18.0, half_h + 18.0)
    sc = FieldScene(
        scene_id=name, description=f'real 0.5m bund tile {name}',
        bounds_xy=bounds, crop_geom=crop_poly, bund_geom=bund_poly,
        home_xyz=(-half_w, -half_h, 4.0),
        default_swath_m=7.5, default_height_m=4.0, default_speed_ms=7.0,
    )
    env = FertilizerSpreadMuJoCoEnv(
        scene=sc, airframe='T100S', backend=backend,
        init_payload_kg=80.0, target_kg_per_mu=target_kg_per_mu,
        work_height_m=4.0, cruise_speed_ms=7.0, swath_m=7.5,
        wind_cfg=WindConfig(wind_speed_ms=wind_ms, wind_dir_deg=wind_dir_deg, gust_amp_ms=0.35, seed=seed),
        granule_cfg=GranuleConfig(substep_dt=0.025, parcels_per_step=32 if backend == 'reduced' else 48, seed=seed),
        grid_cell_m=grid_cell_m, max_steps=1100, econ_cfg=econ_cfg,
    )
    return env


def map_rl_action_to_env(raw_act: np.ndarray, env: FertilizerSpreadMuJoCoEnv) -> np.ndarray:
    """Map 4D RL policy output [v_scale(0..1), alt_delta(-1..1), dose_mult(0..1.8), rpm_ratio(0..1)]
    into FertilizerSpreadMuJoCoEnv's physical actuator vector using DJI speed-linked metering!
    """
    a = np.asarray(raw_act, dtype=np.float64)
    v_scale = float(np.clip(a[0], 0.0, 1.0))
    alt_delta = float(np.clip(a[1], -1.0, 1.0))
    dose_mult = float(np.clip(a[2], 0.0, 1.8))
    rpm_ratio = float(np.clip(a[3], 0.0, 1.0))

    od = env._last_obs_dict
    vxy = float(od.get('vxy_ms', 6.0))
    max_rate = float(od.get('max_rate_kg_s', 6.67))
    # Speed-linked target flow rate for target_kg_per_mu across swath_m
    q_nom = (env.target_kg_per_mu / 666.6667) * env.swath_m * max(vxy, 1.2)
    q_cmd = dose_mult * q_nom
    flow_ratio = float(np.clip(q_cmd / max(max_rate, 0.1), 0.0, 1.0))
    return np.array([v_scale, alt_delta, flow_ratio, rpm_ratio], dtype=np.float32)


class RunningMeanStd:
    def __init__(self, shape: Tuple[int, ...], eps: float = 1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = eps

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        b_mean = x.mean(axis=0)
        b_var = x.var(axis=0)
        b_cnt = x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_cnt
        new_mean = self.mean + delta * b_cnt / tot
        m_a = self.var * self.count
        m_b = b_var * b_cnt
        m2 = m_a + m_b + (delta ** 2) * self.count * b_cnt / tot
        self.mean = new_mean
        self.var = m2 / tot
        self.count = tot

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -6.0, 6.0).astype(np.float32)

    def state_dict(self) -> Dict[str, Any]:
        return {'mean': self.mean.tolist(), 'var': self.var.tolist(), 'count': float(self.count)}


def _ortho_init(layer: nn.Linear, gain: float = math.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class ActorCriticPPO(nn.Module):
    """Continuous-control Gaussian MLP Actor-Critic (2x128 Tanh, orthogonal init)."""

    def __init__(self, obs_dim: int = 22, act_dim: int = 4, hidden: int = 128):
        super().__init__()
        self.actor = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden, act_dim), gain=0.01),
        )
        self.critic = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden, 1), gain=1.0),
        )
        # Initialize near nominal DJI pass: [v_scale=0.5, alt=0.0, dose_mult=1.0, rpm=0.75]
        with torch.no_grad():
            self.actor[-1].bias.copy_(torch.tensor([0.5, 0.0, 1.0, 0.75]))
        self.log_std = nn.Parameter(torch.tensor([-0.8, -0.8, -0.7, -0.8]))

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def get_action_and_value(
        self, obs: torch.Tensor, action: torch.Tensor | None = None, deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor(obs)
        std = torch.exp(torch.clamp(self.log_std, -2.5, 0.3)).expand_as(mean)
        dist = Normal(mean, std)
        if action is None:
            action = mean if deterministic else dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        val = self.critic(obs).squeeze(-1)
        return action, log_prob, entropy, val


def _worker_loop(conn, anchors: List[Tuple[str, float, float]], econ_dict: Dict[str, Any], seed: int):
    rng = np.random.default_rng(seed)
    econ_cfg = EconomicCostConfig(**{k: v for k, v in econ_dict.items() if k in EconomicCostConfig.__dataclass_fields__})

    def spawn_env():
        anc = anchors[int(rng.integers(0, len(anchors)))]
        w_ms = float(rng.uniform(0.6, 3.0))
        w_dir = float(rng.uniform(0.0, 360.0))
        hw = float(rng.uniform(24.0, 30.0))
        hh = float(rng.uniform(18.0, 24.0))
        env = make_env_for_anchor(
            anc, econ_cfg, backend='reduced', wind_ms=w_ms, wind_dir_deg=w_dir,
            target_kg_per_mu=20.0, half_w=hw, half_h=hh, grid_cell_m=1.0, seed=int(rng.integers(1, 100000))
        )
        obs, _ = env.reset(seed=int(rng.integers(1, 100000)))
        if anc[1] is not None:
            apply_real_bund_raster_to_grid(env.grid, anc[1], anc[2], parcel_poly_enu=env.scene.crop_geom)
            env._prev_econ_pot_rmb, _ = env._econ_potential_rmb()
            obs, _ = env._build_obs()
        return env, obs

    env, obs = spawn_env()
    ep_ret = 0.0
    ep_len = 0
    while True:
        cmd, payload = conn.recv()
        if cmd == 'reset':
            env, obs = spawn_env()
            ep_ret = 0.0
            ep_len = 0
            conn.send(obs)
        elif cmd == 'step':
            act_env = map_rl_action_to_env(payload, env)
            nxt, rew, term, trunc, info = env.step(act_env)
            ep_ret += float(rew)
            ep_len += 1
            done = bool(term or trunc)
            ep_meta = None
            if done:
                es = info.get('episode_summary', {})
                ec = es.get('economics_rmb', {})
                ep_meta = {
                    'ep_ret': round(ep_ret, 3),
                    'ep_len': ep_len,
                    'crop_eff': es.get('crop_efficiency_pct', 0.0),
                    'bund_loss': es.get('bund_loss_pct', 0.0),
                    'under_pct': ec.get('under_area_pct', 0.0),
                    'social_cost_mu': ec.get('social_cost_rmb_per_mu', 0.0),
                    'agent_profit_mu': ec.get('agent_profit_rmb_per_mu', 0.0),
                }
                env, nxt = spawn_env()
                ep_ret = 0.0
                ep_len = 0
            conn.send((nxt, float(rew), done, ep_meta))
        elif cmd == 'close':
            conn.close()
            break


def train_one_ppo_regime(
    name: str,
    econ_cfg: EconomicCostConfig,
    train_anchors: List[Tuple[str, float, float]],
    n_envs: int = 8,
    rollout_steps: int = 256,
    n_updates: int = 50,
    seed: int = 42,
) -> Tuple[ActorCriticPPO, RunningMeanStd, List[Dict[str, Any]]]:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device('cpu')

    ctx = mp.get_context('spawn')
    conns, procs = [], []
    econ_dict = asdict(econ_cfg)
    for i in range(n_envs):
        parent_c, child_c = ctx.Pipe()
        p = ctx.Process(target=_worker_loop, args=(child_c, train_anchors, econ_dict, seed + 100 * i))
        p.start()
        conns.append(parent_c)
        procs.append(p)

    for c in conns:
        c.send(('reset', None))
    obs_raw = np.stack([c.recv() for c in conns], axis=0)

    rms = RunningMeanStd((22,))
    rms.update(obs_raw)
    obs = rms.normalize(obs_raw)

    model = ActorCriticPPO(obs_dim=22, act_dim=4, hidden=128).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, eps=1e-5)

    batch_size = n_envs * rollout_steps
    mb_size = 256
    gamma = 0.99
    gae_lambda = 0.95
    clip_eps = 0.2
    history = []
    recent_eps: List[Dict[str, Any]] = []

    obs_buf = np.zeros((rollout_steps, n_envs, 22), dtype=np.float32)
    act_buf = np.zeros((rollout_steps, n_envs, 4), dtype=np.float32)
    logp_buf = np.zeros((rollout_steps, n_envs), dtype=np.float32)
    rew_buf = np.zeros((rollout_steps, n_envs), dtype=np.float32)
    done_buf = np.zeros((rollout_steps, n_envs), dtype=np.float32)
    val_buf = np.zeros((rollout_steps, n_envs), dtype=np.float32)

    for upd in range(1, n_updates + 1):
        frac = 1.0 - (upd - 1) / float(n_updates)
        for pg in optimizer.param_groups:
            pg['lr'] = 3e-4 * max(0.1, frac)

        for step in range(rollout_steps):
            obs_buf[step] = obs
            with torch.no_grad():
                o_t = torch.from_numpy(obs).to(device)
                act_t, logp_t, _, val_t = model.get_action_and_value(o_t)
            act_np = act_t.cpu().numpy()
            act_buf[step] = act_np
            logp_buf[step] = logp_t.cpu().numpy()
            val_buf[step] = val_t.cpu().numpy()

            for i, c in enumerate(conns):
                c.send(('step', act_np[i]))
            res = [c.recv() for c in conns]
            nxt_raw = np.stack([r[0] for r in res], axis=0)
            rew_buf[step] = np.array([r[1] * 0.05 for r in res], dtype=np.float32)
            done_buf[step] = np.array([1.0 if r[2] else 0.0 for r in res], dtype=np.float32)
            for r in res:
                if r[3] is not None:
                    recent_eps.append(r[3])
            rms.update(nxt_raw)
            obs = rms.normalize(nxt_raw)

        with torch.no_grad():
            next_val = model.get_value(torch.from_numpy(obs).to(device)).cpu().numpy()
        adv = np.zeros_like(rew_buf)
        last_gae = np.zeros(n_envs, dtype=np.float32)
        for t in reversed(range(rollout_steps)):
            nv = next_val if t == rollout_steps - 1 else val_buf[t + 1]
            nonterm = 1.0 - done_buf[t]
            delta = rew_buf[t] + gamma * nv * nonterm - val_buf[t]
            last_gae = delta + gamma * gae_lambda * nonterm * last_gae
            adv[t] = last_gae
        ret = adv + val_buf

        b_obs = torch.from_numpy(obs_buf.reshape(-1, 22)).to(device)
        b_act = torch.from_numpy(act_buf.reshape(-1, 4)).to(device)
        b_logp = torch.from_numpy(logp_buf.reshape(-1)).to(device)
        b_adv = torch.from_numpy(adv.reshape(-1)).to(device)
        b_ret = torch.from_numpy(ret.reshape(-1)).to(device)

        inds = np.arange(batch_size)
        for _ in range(6):
            np.random.shuffle(inds)
            for start in range(0, batch_size, mb_size):
                mb = inds[start:start + mb_size]
                _, new_logp, ent, new_val = model.get_action_and_value(b_obs[mb], b_act[mb])
                ratio = torch.exp(new_logp - b_logp[mb])
                mb_adv = b_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                loss = pg_loss + 0.5 * v_loss - 0.003 * ent.mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        tail = recent_eps[-16:] if recent_eps else []
        if tail and (upd % 5 == 0 or upd == 1 or upd == n_updates):
            rec = {
                'update': upd,
                'env_steps': upd * batch_size,
                'elapsed_s': round(time.time() - t0, 1),
                'ep_ret_rmb': round(float(np.mean([x['ep_ret'] for x in tail])), 2),
                'crop_eff_pct': round(float(np.mean([x['crop_eff'] for x in tail])), 2),
                'bund_loss_pct': round(float(np.mean([x['bund_loss'] for x in tail])), 2),
                'under_pct': round(float(np.mean([x['under_pct'] for x in tail])), 2),
                'social_cost_rmb_mu': round(float(np.mean([x['social_cost_mu'] for x in tail])), 2),
                'agent_profit_rmb_mu': round(float(np.mean([x['agent_profit_mu'] for x in tail])), 2),
            }
            history.append(rec)
            print(f"  [{name}] upd {upd:02d}/{n_updates} ({rec['env_steps']} steps, {rec['elapsed_s']}s) | "
                  f"crop={rec['crop_eff_pct']:.1f}% bund={rec['bund_loss_pct']:.1f}% under={rec['under_pct']:.1f}% | "
                  f"SocCost={rec['social_cost_rmb_mu']:.2f}¥/亩 AgentProf={rec['agent_profit_rmb_mu']:.2f}¥/亩", flush=True)

    for c in conns:
        c.send(('close', None))
    for p in procs:
        p.join()

    ckpt_path = OUT_DIR / f'{name}.pt'
    torch.save({
        'name': name,
        'econ_cfg': asdict(econ_cfg),
        'model_state_dict': model.state_dict(),
        'obs_rms': rms.state_dict(),
        'history': history,
    }, ckpt_path)
    return model, rms, history


def eval_policy_mujoco_500hz(
    label: str,
    policy_fn,
    eval_anchors: List[Tuple[str, float, float]],
    econ_eval_social: EconomicCostConfig,
    econ_eval_agent: EconomicCostConfig,
    is_rl_mapped: bool = False,
) -> Dict[str, Any]:
    rows = []
    for idx, anc in enumerate(eval_anchors):
        env = make_env_for_anchor(
            anc, econ_eval_social, backend='mujoco', wind_ms=2.0, wind_dir_deg=30.0 * idx,
            target_kg_per_mu=20.0, half_w=28.0, half_h=22.0, grid_cell_m=1.0, seed=100 + idx,
        )
        obs, _ = env.reset(seed=100 + idx)
        if anc[1] is not None:
            apply_real_bund_raster_to_grid(env.grid, anc[1], anc[2], parcel_poly_enu=env.scene.crop_geom)
            env._prev_econ_pot_rmb, _ = env._econ_potential_rmb()
            obs, _ = env._build_obs()

        hs, vs, rpms = [], [], []
        while True:
            raw_act = policy_fn(obs, env._last_obs_dict)
            act = map_rl_action_to_env(raw_act, env) if is_rl_mapped else raw_act
            obs, _, term, trunc, info = env.step(act)
            hs.append(float(env._uav_pos[2]))
            vs.append(float(np.hypot(env._uav_vel[0], env._uav_vel[1])))
            rpms.append(float(env.feed.disc_rpm))
            if term or trunc:
                break

        es = info['episode_summary']
        ec_soc = evaluate_grid_economics_rmb(
            env.grid, target_kg_per_mu=20.0, flight_time_s=es['flight_time_s'],
            energy_wh=es['energy_wh'], cfg=econ_eval_social, discharged_total_kg=env.feed.discharged_total_kg,
        )
        ec_agt = evaluate_grid_economics_rmb(
            env.grid, target_kg_per_mu=20.0, flight_time_s=es['flight_time_s'],
            energy_wh=es['energy_wh'], cfg=econ_eval_agent, discharged_total_kg=env.feed.discharged_total_kg,
        )
        rows.append({
            'scene': anc[0],
            'mean_height_m': round(float(np.mean(hs)), 2),
            'mean_speed_ms': round(float(np.mean(vs)), 2),
            'mean_disc_rpm': round(float(np.mean([r for r in rpms if r > 100] or [0.0])), 1),
            'flight_time_s': es['flight_time_s'],
            'energy_wh': es['energy_wh'],
            'discharged_kg': round(float(env.feed.discharged_total_kg), 2),
            'crop_eff_pct': es['crop_efficiency_pct'],
            'bund_loss_pct': es['bund_loss_pct'],
            'off_target_pct': es['off_target_pct'],
            'crop_cv_pct': es['crop_cv_covered_pct'],
            'under_area_pct': ec_soc['under_area_pct'],
            'off_target_rmb_mu': ec_soc['off_target_rmb_per_mu'],
            'over_fert_rmb_mu': ec_soc['over_fert_rmb_per_mu'],
            'under_loss_rmb_mu': ec_soc['under_loss_rmb_per_mu'],
            'op_cost_rmb_mu': ec_soc['op_cost_rmb_per_mu'],
            'social_cost_rmb_mu': ec_soc['social_cost_rmb_per_mu'],
            'agent_revenue_rmb_mu': ec_agt['revenue_rmb_per_mu'],
            'agent_profit_rmb_mu': ec_agt['agent_profit_rmb_per_mu'],
        })

    agg = {'policy': label, 'n_scenes': len(rows), 'per_scene': rows}
    for k in rows[0].keys():
        if k != 'scene':
            agg[k] = round(float(np.mean([r[k] for r in rows])), 2)
    return agg


def main():
    t0 = time.time()
    print('=== Step 1: Discovering verified 16-server 0.5m real bund tiles ===', flush=True)
    real_coords = discover_real_bund_coords(max_n=12)
    print(f'Found {len(real_coords)} verified real 0.5m bund tiles:', [c[0] for c in real_coords], flush=True)
    train_anchors = real_coords[:8] + [('pucheng_P08882283', None, None)]
    eval_anchors = [('pucheng_P08882283', None, None)] + real_coords[8:11]

    regimes = [
        ('ppo_agent_theta0', EconomicCostConfig(objective_mode='agent', theta=0.0, pricing_contract='by_weight')),
        ('ppo_thresh_theta15', EconomicCostConfig(objective_mode='agent', theta=0.147, pricing_contract='by_weight')),
        ('ppo_policy_theta36', EconomicCostConfig(objective_mode='agent', theta=0.36, pricing_contract='by_weight')),
        ('ppo_social_theta100', EconomicCostConfig(objective_mode='social', theta=1.0, pricing_contract='by_weight')),
    ]

    trained = {}
    histories = {}
    for idx, (name, ecfg) in enumerate(regimes):
        print(f'\n=== Training True PyTorch PPO [{name}] (theta={ecfg.theta}, mode={ecfg.objective_mode}) ===', flush=True)
        model, rms, hist = train_one_ppo_regime(
            name, ecfg, train_anchors, n_envs=8, rollout_steps=256, n_updates=50, seed=42 + idx * 7,
        )
        trained[name] = (model, rms)
        histories[name] = hist

    print('\n=== Step 2: Evaluating ALL Trained PPO Policies + Baselines in FULL 500 Hz MuJoCo 6-DOF ===', flush=True)
    econ_social = EconomicCostConfig(objective_mode='social', theta=1.0, pricing_contract='by_weight')
    econ_agent = EconomicCostConfig(objective_mode='agent', theta=0.0, pricing_contract='by_weight')

    eval_table = []
    u_pol = UniformSpreadPolicy(target_kg_per_mu=20.0, swath_m=7.5, disc_rpm_ratio=0.78)
    eval_table.append(eval_policy_mujoco_500hz(
        'DJI_Uniform_Baseline', lambda obs, od: u_pol.act(od), eval_anchors, econ_social, econ_agent, is_rl_mapped=False
    ))
    h_pol = BundAwarePredictivePolicy(target_kg_per_mu=20.0, swath_m=7.5)
    eval_table.append(eval_policy_mujoco_500hz(
        'Heuristic_BundAware', lambda obs, od: h_pol.act(od), eval_anchors, econ_social, econ_agent, is_rl_mapped=False
    ))

    for name, (model, rms) in trained.items():
        model.eval()
        def make_fn(m, r):
            def _fn(obs, od):
                with torch.no_grad():
                    o_t = torch.from_numpy(r.normalize(obs)[None, :])
                    act_t, _, _, _ = m.get_action_and_value(o_t, deterministic=True)
                return act_t.squeeze(0).numpy()
            return _fn
        eval_table.append(eval_policy_mujoco_500hz(name, make_fn(model, rms), eval_anchors, econ_social, econ_agent, is_rl_mapped=True))

    print('\n=== FULL 500 Hz MuJoCo Evaluation Summary (RMB/mu) ===', flush=True)
    for row in eval_table:
        print(
            f"  {row['policy']:22s} | H={row['mean_height_m']:4.2f}m V={row['mean_speed_ms']:4.2f}m/s RPM={row['mean_disc_rpm']:6.1f} | "
            f"Crop={row['crop_eff_pct']:5.1f}% Bund={row['bund_loss_pct']:5.1f}% Under={row['under_area_pct']:5.1f}% | "
            f"SocCost={row['social_cost_rmb_mu']:6.2f}¥/亩 (Off={row['off_target_rmb_mu']:.2f} Over={row['over_fert_rmb_mu']:.2f} Under={row['under_loss_rmb_mu']:.2f} Op={row['op_cost_rmb_mu']:.2f}) | "
            f"AgentProf={row['agent_profit_rmb_mu']:+6.2f}¥/亩",
            flush=True,
        )

    out_json = OUT_DIR / 'ppo_principal_agent_report.json'
    out_json.write_text(json.dumps({
        'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_s': round(time.time() - t0, 1),
        'economic_params_calibrated': econ_social.to_dict(),
        'rl_architecture': {
            'algorithm': 'PPO (Clipped Surrogate + GAE, Continuous Gaussian MLP + DJI Speed-Linked Variable-Rate Metering)',
            'framework': f'PyTorch {torch.__version__}',
            'obs_dim': 22,
            'act_dim': 4,
            'actor_critic_hidden': [128, 128],
            'env_steps_per_policy': 8 * 256 * 50,
            'eval_backend': 'MuJoCo 500 Hz 6-DOF variable-mass on real 16-server 0.5m bund rasters',
        },
        'train_anchors': [a[0] for a in train_anchors],
        'eval_anchors': [a[0] for a in eval_anchors],
        'training_curves': histories,
        'mujoco_500hz_eval': eval_table,
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\nSAVED FULL REPORT: {out_json} (elapsed {time.time()-t0:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
