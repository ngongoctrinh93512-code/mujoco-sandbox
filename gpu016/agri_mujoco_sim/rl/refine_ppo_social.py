import json, time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import multiprocessing as mp

import sys, os
sys.path.insert(0, '/data/agri_mujoco_sim')
if sys.version_info >= (3, 12) and os.path.exists('/data/agri_mujoco_sim/.py312_deps'):
    sys.path.insert(0, '/data/agri_mujoco_sim/.py312_deps')

from core.economic_objective import EconomicCostConfig
from rl.train_ppo_principal_agent import (
    OUT_DIR, ActorCriticPPO, RunningMeanStd, _worker_loop,
    discover_real_bund_coords, eval_policy_mujoco_500hz,
)

def main():
    t0 = time.time()
    real_coords = discover_real_bund_coords(max_n=12)
    train_anchors = real_coords[:8] + [('pucheng_P08882283', None, None)]
    eval_anchors = [('pucheng_P08882283', None, None)] + real_coords[8:11]

    econ_soc = EconomicCostConfig(objective_mode='social', theta=1.0, pricing_contract='by_weight')
    econ_agt = EconomicCostConfig(objective_mode='agent', theta=0.0, pricing_contract='by_weight')

    n_envs, rollout_steps, n_updates = 8, 256, 70
    torch.manual_seed(123)
    np.random.seed(123)
    ctx = mp.get_context('spawn')
    conns, procs = [], []
    for i in range(n_envs):
        pc, cc = ctx.Pipe()
        p = ctx.Process(target=_worker_loop, args=(cc, train_anchors, asdict(econ_soc), 123 + 100 * i))
        p.start()
        conns.append(pc)
        procs.append(p)

    for c in conns: c.send(('reset', None))
    obs_raw = np.stack([c.recv() for c in conns], axis=0)
    rms = RunningMeanStd((22,))
    rms.update(obs_raw)
    obs = rms.normalize(obs_raw)

    model = ActorCriticPPO(obs_dim=22, act_dim=4, hidden=128)
    with torch.no_grad():
        model.actor[-1].bias.copy_(torch.tensor([0.45, -0.5, 1.0, 0.65]))
    opt = torch.optim.Adam(model.parameters(), lr=2.5e-4, eps=1e-5)

    batch_size = n_envs * rollout_steps
    obs_buf = np.zeros((rollout_steps, n_envs, 22), dtype=np.float32)
    act_buf = np.zeros((rollout_steps, n_envs, 4), dtype=np.float32)
    logp_buf = np.zeros((rollout_steps, n_envs), dtype=np.float32)
    rew_buf = np.zeros((rollout_steps, n_envs), dtype=np.float32)
    done_buf = np.zeros((rollout_steps, n_envs), dtype=np.float32)
    val_buf = np.zeros((rollout_steps, n_envs), dtype=np.float32)

    recent_eps, history = [], []
    best_soc = 1e9
    best_state = None
    best_rms = None

    for upd in range(1, n_updates + 1):
        frac = 1.0 - (upd - 1) / float(n_updates)
        for pg in opt.param_groups: pg['lr'] = 2.5e-4 * max(0.08, frac)

        for step in range(rollout_steps):
            obs_buf[step] = obs
            with torch.no_grad():
                act_t, logp_t, _, val_t = model.get_action_and_value(torch.from_numpy(obs))
            act_np = act_t.numpy()
            act_buf[step], logp_buf[step], val_buf[step] = act_np, logp_t.numpy(), val_t.numpy()
            for i, c in enumerate(conns): c.send(('step', act_np[i]))
            res = [c.recv() for c in conns]
            nxt_raw = np.stack([r[0] for r in res], axis=0)
            rew_buf[step] = np.array([r[1] * 0.015 for r in res], dtype=np.float32)
            done_buf[step] = np.array([1.0 if r[2] else 0.0 for r in res], dtype=np.float32)
            for r in res:
                if r[3] is not None: recent_eps.append(r[3])
            rms.update(nxt_raw)
            obs = rms.normalize(nxt_raw)

        with torch.no_grad():
            nv_last = model.get_value(torch.from_numpy(obs)).numpy()
        adv = np.zeros_like(rew_buf)
        last_gae = np.zeros(n_envs, dtype=np.float32)
        for t in reversed(range(rollout_steps)):
            nv = nv_last if t == rollout_steps - 1 else val_buf[t + 1]
            nt = 1.0 - done_buf[t]
            last_gae = (rew_buf[t] + 0.99 * nv * nt - val_buf[t]) + 0.99 * 0.95 * nt * last_gae
            adv[t] = last_gae
        ret = adv + val_buf

        b_obs = torch.from_numpy(obs_buf.reshape(-1, 22))
        b_act = torch.from_numpy(act_buf.reshape(-1, 4))
        b_logp = torch.from_numpy(logp_buf.reshape(-1))
        b_adv = torch.from_numpy(adv.reshape(-1))
        b_ret = torch.from_numpy(ret.reshape(-1))

        inds = np.arange(batch_size)
        for _ in range(6):
            np.random.shuffle(inds)
            for st in range(0, batch_size, 256):
                mb = inds[st:st + 256]
                _, nlp, ent, nv = model.get_action_and_value(b_obs[mb], b_act[mb])
                ratio = torch.exp(nlp - b_logp[mb])
                ma = (b_adv[mb] - b_adv[mb].mean()) / (b_adv[mb].std() + 1e-8)
                pg = torch.max(-ma * ratio, -ma * torch.clamp(ratio, 0.8, 1.2)).mean()
                vf = 0.5 * ((nv - b_ret[mb]) ** 2).mean()
                loss = pg + 0.5 * vf - 0.002 * ent.mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()

        tail = recent_eps[-16:] if recent_eps else []
        if tail:
            sc_mu = float(np.mean([x['social_cost_mu'] for x in tail]))
            if upd >= 10 and sc_mu < best_soc:
                best_soc = sc_mu
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                best_rms = rms.state_dict()
            if upd % 10 == 0 or upd == 1 or upd == n_updates:
                rec = {
                    'update': upd, 'env_steps': upd * batch_size, 'elapsed_s': round(time.time() - t0, 1),
                    'crop_eff_pct': round(float(np.mean([x['crop_eff'] for x in tail])), 2),
                    'bund_loss_pct': round(float(np.mean([x['bund_loss'] for x in tail])), 2),
                    'under_pct': round(float(np.mean([x['under_pct'] for x in tail])), 2),
                    'social_cost_rmb_mu': round(sc_mu, 2),
                }
                history.append(rec)
                print(f"  [ppo_social_theta100_v2] upd {upd:02d}/{n_updates} ({rec['elapsed_s']}s) | crop={rec['crop_eff_pct']:.1f}% bund={rec['bund_loss_pct']:.1f}% under={rec['under_pct']:.1f}% | SocCost={rec['social_cost_rmb_mu']:.2f}¥/亩 (best={best_soc:.2f})", flush=True)

    for c in conns: c.send(('close', None))
    for p in procs: p.join()

    if best_state is not None:
        model.load_state_dict(best_state)
        rms.mean = np.array(best_rms['mean'])
        rms.var = np.array(best_rms['var'])
        rms.count = best_rms['count']

    torch.save({
        'name': 'ppo_social_theta100',
        'econ_cfg': asdict(econ_soc),
        'model_state_dict': model.state_dict(),
        'obs_rms': rms.state_dict(),
        'history': history,
    }, OUT_DIR / 'ppo_social_theta100.pt')

    rep_p = OUT_DIR / 'ppo_principal_agent_report.json'
    rep = json.loads(rep_p.read_text())
    model.eval()
    def _fn(obs, od):
        with torch.no_grad():
            act_t, _, _, _ = model.get_action_and_value(torch.from_numpy(rms.normalize(obs)[None, :]), deterministic=True)
        return act_t.squeeze(0).numpy()

    soc_eval = eval_policy_mujoco_500hz('ppo_social_theta100', _fn, eval_anchors, econ_soc, econ_agt, is_rl_mapped=True)
    rep['mujoco_500hz_eval'] = [r for r in rep['mujoco_500hz_eval'] if r['policy'] != 'ppo_social_theta100'] + [soc_eval]
    rep['training_curves']['ppo_social_theta100'] = history
    rep_p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding='utf-8')

    print('\n=== UPDATED FULL 500 Hz MuJoCo Evaluation Summary (RMB/mu) ===', flush=True)
    for row in rep['mujoco_500hz_eval']:
        print(
            f"  {row['policy']:22s} | H={row['mean_height_m']:4.2f}m V={row['mean_speed_ms']:4.2f}m/s RPM={row['mean_disc_rpm']:6.1f} | "
            f"Crop={row['crop_eff_pct']:5.1f}% Bund={row['bund_loss_pct']:5.1f}% Under={row['under_area_pct']:5.1f}% | "
            f"SocCost={row['social_cost_rmb_mu']:6.2f}¥/亩 (Off={row['off_target_rmb_mu']:.2f} Over={row['over_fert_rmb_mu']:.2f} Under={row['under_loss_rmb_mu']:.2f} Op={row['op_cost_rmb_mu']:.2f}) | "
            f"AgentProf={row['agent_profit_rmb_mu']:+6.2f}¥/亩",
            flush=True,
        )

if __name__ == '__main__':
    main()
