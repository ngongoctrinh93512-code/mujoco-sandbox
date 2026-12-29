"""Train PyTorch 2.7.1 Residual-PPO Dual-Frontier for Crop Protection Spraying (植保)
on gpu016 GPU 10 inside Agri-MuJoCo CropSprayMuJoCoEnv:
  1. SprayPPO_Social (theta = 1.0): minimizes spray drift + canopy under-coverage + labor + energy
     (exact farmer + pilot social welfare optimum)
  2. SprayPPO_Agent  (theta = 0.0): myopic per-mu piece-rate pilot (p_a = 10 RMB/mu) maximizing
     private profit/hr (flies high & fast, sacrificing droplet canopy penetration & drift control)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, '/data/agri_mujoco_sim')
if sys.version_info >= (3, 12) and os.path.exists('/data/agri_mujoco_sim/.py312_deps'):
    sys.path.insert(0, '/data/agri_mujoco_sim/.py312_deps')

from core.field_scenes import build_regular_bund_scene  # noqa: E402
from core.wind_downwash import WindConfig  # noqa: E402
from rl.train_ppo_principal_agent import ActorCriticPPO, RunningMeanStd  # noqa: E402
from spraying.droplet_physics import DropletConfig  # noqa: E402
from spraying.spray_env import CropSprayMuJoCoEnv  # noqa: E402

OUT_DIR = Path('/data/agri_mujoco_sim/outputs/three_task_econ_rl')
OUT_DIR.mkdir(parents=True, exist_ok=True)


def map_spray_residual_action(raw_a: np.ndarray, env: CropSprayMuJoCoEnv) -> np.ndarray:
    """Headland turn-shutoff interlock + continuous 4D residual control around nominal spray parameters:
      [v_scale in [0.45, 1.0], alt_delta in [-1.0, +1.0], flow_ratio in [0.5, 1.0], nozzle_rpm_ratio in [0.2, 1.0]]
    """
    a = np.clip(raw_a, -1.0, 1.0)
    v_scale = float(0.45 + 0.55 * (0.5 * (a[0] + 1.0)))
    alt_delta = float(a[1])  # -1 -> low ~1.8m, +1 -> high ~4.5m around default 3.0m
    wp = env._waypoints[min(env._wp_idx, len(env._waypoints) - 1)]
    if wp.get('kind', '') != 'pass':
        flow_ratio = 0.0
    else:
        flow_ratio = float(0.55 + 0.45 * (0.5 * (a[2] + 1.0)))
    nozzle_ratio = float(0.25 + 0.75 * (0.5 * (a[3] + 1.0)))
    return np.array([v_scale, alt_delta, flow_ratio, nozzle_ratio], dtype=np.float32)


def compute_spray_econ_rmb(es: Dict[str, Any], area_mu: float, theta: float) -> Dict[str, float]:
    """Principal-Agent spraying economics (RMB/mu):
      - Pilot paid p_a = 10.0 RMB/mu (standard Fujian rice spraying piece-rate)
      - Pilot direct costs: labor w = 30 RMB/hr + battery/diesel c_E = 0.0085 RMB/Wh
      - Farmer external costs (internalized with weight theta in [0, 1]):
          * Off-target pesticide drift loss (pesticide c_pest = 28 RMB/mu * drift_frac)
          * Canopy under-coverage / pest control failure penalty (y_pest = 180 RMB/mu * under_frac)
    """
    mu = max(area_mu, 0.2)
    t_s = float(es.get('flight_time_s', 60.0))
    e_wh = float(es.get('energy_wh', 80.0))
    dep = es.get('deposition', {}) or {}
    can = es.get('canopy_and_drift', {}) or {}
    drift_pct = float(can.get('airborne_drift_pct', 0.0)) + float(dep.get('bund_loss_pct', 0.0)) + float(dep.get('oob_loss_pct', 0.0))
    cov_pct = float(dep.get('crop_efficiency_pct', 70.0))
    under_pct = float(dep.get('under_area_pct', max(0.0, 100.0 - cov_pct)))

    labor_mu = (30.0 * (t_s / 3600.0)) / mu
    energy_mu = (0.0085 * e_wh) / mu
    pilot_cost_mu = labor_mu + energy_mu
    pilot_profit_mu = 10.0 - pilot_cost_mu
    # Private hourly profit rate (RMB/hr) — key myopic incentive under per-mu piece rate!
    pilot_profit_per_hr = (pilot_profit_mu * mu) / max(t_s / 3600.0, 1e-4)

    drift_rmb_mu = 28.0 * (drift_pct / 100.0)
    pest_fail_rmb_mu = 180.0 * (under_pct / 100.0) * 0.45
    externality_mu = drift_rmb_mu + pest_fail_rmb_mu
    social_cost_mu = pilot_cost_mu + externality_mu
    principal_agent_obj_mu = pilot_profit_mu - theta * externality_mu
    return {
        'pilot_cost_rmb_mu': round(pilot_cost_mu, 3),
        'pilot_profit_rmb_mu': round(pilot_profit_mu, 3),
        'pilot_profit_rmb_hr': round(pilot_profit_per_hr, 2),
        'drift_rmb_mu': round(drift_rmb_mu, 3),
        'pest_fail_rmb_mu': round(pest_fail_rmb_mu, 3),
        'externality_rmb_mu': round(externality_mu, 3),
        'social_cost_rmb_mu': round(social_cost_mu, 3),
        'pa_objective_rmb_mu': round(principal_agent_obj_mu, 3),
    }


def train_spray_regime(name: str, theta: float, device: torch.device, n_iters: int = 28) -> Dict[str, Any]:
    t0 = time.time()
    sc = build_regular_bund_scene()
    area_mu = float(sc.crop_geom.area / 666.6667)

    env = CropSprayMuJoCoEnv(
        scene=sc, airframe='T100S', backend='reduced',
        init_tank_kg=35.0, work_height_m=3.0, cruise_speed_ms=5.5, swath_m=6.0,
        wind_cfg=WindConfig(wind_speed_ms=2.8, wind_dir_deg=35.0, gust_amp_ms=0.4, seed=42),
        droplet_cfg=DropletConfig(seed=42),
        grid_cell_m=1.0, max_steps=260,
    )
    obs_dim = env.observation_space.shape[0]
    net = ActorCriticPPO(obs_dim=obs_dim, act_dim=4, hidden=128).to(device)
    opt = optim.Adam(net.parameters(), lr=3e-4, eps=1e-5)
    rms = RunningMeanStd((obs_dim,))

    best_score = -1e9
    best_state = None
    best_rms = None
    best_eval = None

    for it in range(1, n_iters + 1):
        obs_buf, act_buf, logp_buf, val_buf, rew_buf, done_buf = [], [], [], [], [], []
        # Collect 4 episodes per PPO update
        for ep in range(4):
            obs, _ = env.reset(seed=100 * it + ep)
            ep_obs, ep_act, ep_lp, ep_val = [], [], [], []
            hs, vs, rpms = [], [], []
            while True:
                rms.update(obs[None, :])
                n_obs = rms.normalize(obs)
                with torch.no_grad():
                    a_t, lp_t, _, v_t = net.get_action_and_value(
                        torch.from_numpy(n_obs[None, :]).to(device), deterministic=False
                    )
                a_np = a_t.squeeze(0).cpu().numpy()
                env_act = map_spray_residual_action(a_np, env)
                next_obs, _, term, trunc, info = env.step(env_act)
                ep_obs.append(n_obs)
                ep_act.append(a_np)
                ep_lp.append(float(lp_t.item()))
                ep_val.append(float(v_t.item()))
                hs.append(float(env._uav_pos[2]))
                vs.append(float(np.hypot(env._uav_vel[0], env._uav_vel[1])))
                obs = next_obs
                if term or trunc:
                    break
            es = info.get('episode_summary', {})
            ec = compute_spray_econ_rmb(es, area_mu, theta=theta)
            # Terminal shaped reward aligned with theta:
            # For theta=0 (myopic agent): maximize hourly profit rate (RMB/hr)
            # For theta>0 (social): maximize pa_objective_rmb_mu (pilot profit - theta * farmer externality)
            if theta <= 0.01:
                term_r = (ec['pilot_profit_rmb_hr'] - 150.0) / 50.0
            else:
                term_r = ec['pa_objective_rmb_mu'] / 20.0

            T = len(ep_obs)
            # Distribute reward cleanly across episode (dense height/drift guidance + exact terminal economic payoff)
            step_rews = np.zeros(T, dtype=np.float32)
            for k in range(T):
                # Mild dense shaping consistent with theta (lower height under social, faster speed under agent)
                if theta >= 0.5:
                    step_rews[k] = -0.008 * max(0.0, hs[k] - 2.6) - 0.003 * max(0.0, vs[k] - 5.2)
                else:
                    step_rews[k] = +0.006 * (vs[k] - 4.5)
            step_rews[-1] += float(term_r)

            obs_buf.extend(ep_obs)
            act_buf.extend(ep_act)
            logp_buf.extend(ep_lp)
            val_buf.extend(ep_val)
            rew_buf.extend(step_rews.tolist())
            done_buf.extend([0.0] * (T - 1) + [1.0])

        # GAE + PPO update
        N = len(obs_buf)
        adv = np.zeros(N, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(N)):
            nxt_v = 0.0 if done_buf[t] > 0.5 else val_buf[t + 1]
            delta = rew_buf[t] + 0.99 * nxt_v - val_buf[t]
            last_gae = delta + 0.99 * 0.95 * (1.0 - done_buf[t]) * last_gae
            adv[t] = last_gae
        ret = adv + np.array(val_buf, dtype=np.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        b_obs = torch.tensor(np.array(obs_buf), dtype=torch.float32, device=device)
        b_act = torch.tensor(np.array(act_buf), dtype=torch.float32, device=device)
        b_lp = torch.tensor(np.array(logp_buf), dtype=torch.float32, device=device)
        b_adv = torch.tensor(adv, dtype=torch.float32, device=device)
        b_ret = torch.tensor(ret, dtype=torch.float32, device=device)

        idx_all = np.arange(N)
        for _ in range(4):
            np.random.shuffle(idx_all)
            for s in range(0, N, 128):
                mb = idx_all[s:s + 128]
                _, new_lp, ent, new_v = net.get_action_and_value(b_obs[mb], b_act[mb])
                ratio = (new_lp - b_lp[mb]).exp()
                p1 = -b_adv[mb] * ratio
                p2 = -b_adv[mb] * torch.clamp(ratio, 0.8, 1.2)
                loss = torch.max(p1, p2).mean() + 0.5 * ((new_v - b_ret[mb]) ** 2).mean() - 0.01 * ent.mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

        # Deterministic evaluation every 4 iters
        if it % 4 == 0 or it == n_iters:
            obs, _ = env.reset(seed=42)
            hs, vs, dv50s = [], [], []
            while True:
                n_obs = rms.normalize(obs)
                with torch.no_grad():
                    a_t, _, _, _ = net.get_action_and_value(
                        torch.from_numpy(n_obs[None, :]).to(device), deterministic=True
                    )
                env_act = map_spray_residual_action(a_t.squeeze(0).cpu().numpy(), env)
                obs, _, term, trunc, info = env.step(env_act)
                hs.append(float(env._uav_pos[2]))
                vs.append(float(np.hypot(env._uav_vel[0], env._uav_vel[1])))
                dv50s.append(float(env._last_dv50_um))
                if term or trunc:
                    break
            es = info.get('episode_summary', {})
            ec = compute_spray_econ_rmb(es, area_mu, theta=theta)
            score = ec['pilot_profit_rmb_hr'] if theta <= 0.01 else ec['pa_objective_rmb_mu']
            if score > best_score:
                best_score = score
                best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
                best_rms = {'mean': rms.mean.tolist(), 'var': rms.var.tolist(), 'count': rms.count}
                best_eval = {
                    'name': name,
                    'theta': theta,
                    'alt_mean_m': round(float(np.mean(hs)), 2),
                    'vxy_mean_ms': round(float(np.mean(vs)), 2),
                    'dv50_mean_um': round(float(np.mean(dv50s)), 1),
                    'flight_time_s': round(float(es.get('flight_time_s', 0.0)), 1),
                    'energy_wh': round(float(es.get('energy_wh', 0.0)), 1),
                    'canopy_coverage_pct': round(float((es.get('deposition') or {}).get('crop_efficiency_pct', 0.0)), 2),
                    'off_target_drift_pct': round(float((es.get('canopy_and_drift') or {}).get('airborne_drift_pct', 0.0)) + float((es.get('deposition') or {}).get('bund_loss_pct', 0.0)), 2),
                    'under_coverage_pct': round(float((es.get('deposition') or {}).get('under_area_pct', 0.0)), 2),
                    **ec,
                }
            _dep = es.get('deposition') or {}
            _can = es.get('canopy_and_drift') or {}
            print(f'  [{name} it={it:2d}] H={np.mean(hs):.2f}m v={np.mean(vs):.2f}m/s cov={_dep.get("crop_efficiency_pct",0):.1f}% drift={_can.get("airborne_drift_pct",0)+_dep.get("bund_loss_pct",0):.1f}% soc={ec["social_cost_rmb_mu"]:.2f}¥/亩 pph={ec["pilot_profit_rmb_hr"]:.1f}¥/h', flush=True)

    torch.save({'model_state_dict': best_state, 'obs_rms': best_rms, 'eval': best_eval}, OUT_DIR / f'{name}.pt')
    best_eval['train_wall_s'] = round(time.time() - t0, 1)
    return best_eval


def main():
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'=== Training Spraying Residual-PPO Dual-Frontier on device={dev} ===', flush=True)
    res_soc = train_spray_regime('SprayPPO_Social_theta100', theta=1.0, device=dev, n_iters=16)
    res_agt = train_spray_regime('SprayPPO_Agent_theta0', theta=0.0, device=dev, n_iters=16)
    out = {'SprayPPO_Social_theta100': res_soc, 'SprayPPO_Agent_theta0': res_agt}
    (OUT_DIR / 'spray_ppo_dual_frontier.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\n=== SPRAYING PPO DUAL-FRONTIER COMPLETE ===')
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
