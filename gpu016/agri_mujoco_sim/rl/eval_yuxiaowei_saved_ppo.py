import json, time, sys, os
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, '/data/agri_mujoco_sim')
if sys.version_info >= (3, 12) and os.path.exists('/data/agri_mujoco_sim/.py312_deps'):
    sys.path.insert(0, '/data/agri_mujoco_sim/.py312_deps')

from fertilizer.policies import BundAwarePredictivePolicy, UniformSpreadPolicy
from rl.train_ppo_principal_agent import ActorCriticPPO, RunningMeanStd
from rl.study_yuxiaowei_rl_spreading import (
    OUT_DIR, load_yu_real_bund_parcels, eval_on_yu_parcels_500hz,
)

def main():
    t0 = time.time()
    parcels = load_yu_real_bund_parcels(max_parcels=22)
    eval_idxs = set(np.linspace(1, len(parcels) - 2, 6, dtype=int).tolist())
    train_parcels = [p for i, p in enumerate(parcels) if i not in eval_idxs]
    eval_parcels = [p for i, p in enumerate(parcels) if i in eval_idxs]

    results = []
    yu_auto_pol = UniformSpreadPolicy(target_kg_per_mu=20.5, swath_m=5.92, disc_rpm_ratio=0.80)
    results.append(eval_on_yu_parcels_500hz(
        'Yu_Real_2026_Auto_8.3m', lambda obs, od, env: yu_auto_pol.act(od),
        eval_parcels, work_height_m=8.33, cruise_speed_ms=6.23, swath_m=5.92, is_residual_rl=False,
    ))

    def yu_manual_fn(obs, od, env):
        vxy = float(od.get('vxy_ms', 4.15))
        max_rate = float(od.get('max_rate_kg_s', 6.67))
        q_nom = (20.5 / 666.6667) * 6.0 * max(vxy, 1.5)
        mult = 1.05 if od.get('seg_kind') == 'pass' else 0.35
        fr = float(np.clip(mult * q_nom / max(max_rate, 0.1), 0.0, 1.0))
        return np.array([0.5, 0.0, fr, 0.78], dtype=np.float32)

    results.append(eval_on_yu_parcels_500hz(
        'Yu_Real_Manual_Style', yu_manual_fn,
        eval_parcels, work_height_m=6.50, cruise_speed_ms=4.15, swath_m=6.0, is_residual_rl=False,
    ))
    results.append(eval_on_yu_parcels_500hz(
        'Yu_CF_OnlyLowAlt_3.0m', lambda obs, od, env: yu_auto_pol.act(od),
        eval_parcels, work_height_m=3.0, cruise_speed_ms=6.23, swath_m=5.92, is_residual_rl=False,
    ))
    dji_pol = UniformSpreadPolicy(target_kg_per_mu=20.5, swath_m=7.0, disc_rpm_ratio=0.78)
    results.append(eval_on_yu_parcels_500hz(
        'DJI_Uniform_4.0m', lambda obs, od, env: dji_pol.act(od),
        eval_parcels, work_height_m=4.0, cruise_speed_ms=7.0, swath_m=7.0, is_residual_rl=False,
    ))
    h_pol = BundAwarePredictivePolicy(target_kg_per_mu=20.5, swath_m=7.0)
    results.append(eval_on_yu_parcels_500hz(
        'Heuristic_BundAware', lambda obs, od, env: h_pol.act(od),
        eval_parcels, work_height_m=4.0, cruise_speed_ms=7.0, swath_m=7.0, is_residual_rl=False,
    ))

    histories = {}
    for name in ['ResPPO_Agent_theta0', 'ResPPO_Policy_theta36', 'ResPPO_Social_theta100']:
        ckpt = torch.load(OUT_DIR / f'{name}.pt', map_location='cpu', weights_only=False)
        m = ActorCriticPPO(obs_dim=22, act_dim=4, hidden=128)
        m.load_state_dict(ckpt['model_state_dict'])
        m.eval()
        rms = RunningMeanStd((22,))
        rms.mean = np.array(ckpt['obs_rms']['mean'])
        rms.var = np.array(ckpt['obs_rms']['var'])
        rms.count = ckpt['obs_rms']['count']
        histories[name] = ckpt.get('history', [])
        def make_fn(model_, rms_):
            def _fn(obs, od, env):
                with torch.no_grad():
                    a_t, _, _, _ = model_.get_action_and_value(torch.from_numpy(rms_.normalize(obs)[None, :]), deterministic=True)
                return a_t.squeeze(0).numpy()
            return _fn
        results.append(eval_on_yu_parcels_500hz(
            name, make_fn(m, rms), eval_parcels, work_height_m=4.0, cruise_speed_ms=7.0, swath_m=7.0, is_residual_rl=True
        ))

    theta_grid = [0.0, 0.05, 0.10, 0.147, 0.25, 0.36, 0.50, 0.75, 1.0]
    irl_sweep = []
    for th in theta_grid:
        scores = {r['policy']: round(r['agent_revenue_rmb_mu'] - r['op_cost_rmb_mu'] - th * r['mismatch_rmb_mu'], 2) for r in results}
        irl_sweep.append({'theta': th, 'best_policy': max(scores.items(), key=lambda kv: kv[1])[0], 'net_objective_rmb_mu': scores})

    annual_mu = 5028 * 2.36
    by_name = {r['policy']: r for r in results}
    yu_auto = by_name['Yu_Real_2026_Auto_8.3m']
    yu_man = by_name['Yu_Real_Manual_Style']
    yu_low = by_name['Yu_CF_OnlyLowAlt_3.0m']
    ppo_soc = by_name['ResPPO_Social_theta100']
    ppo_agt = by_name['ResPPO_Agent_theta0']
    yu_actual_soc_mu = 0.968 * yu_man['social_cost_rmb_mu'] + 0.032 * yu_auto['social_cost_rmb_mu']
    yu_actual_off_mu = 0.968 * yu_man['off_target_rmb_mu'] + 0.032 * yu_auto['off_target_rmb_mu']
    yu_actual_prof_mu = 0.968 * yu_man['agent_profit_rmb_mu'] + 0.032 * yu_auto['agent_profit_rmb_mu']

    decomp = {
        'annual_spreading_mu_2026': round(annual_mu, 0),
        'yu_auto_vs_lowalt_saving_rmb_mu': round(yu_auto['social_cost_rmb_mu'] - yu_low['social_cost_rmb_mu'], 2),
        'yu_auto_vs_ppo_social_saving_rmb_mu': round(yu_auto['social_cost_rmb_mu'] - ppo_soc['social_cost_rmb_mu'], 2),
        'yu_manual_vs_ppo_social_saving_rmb_mu': round(yu_man['social_cost_rmb_mu'] - ppo_soc['social_cost_rmb_mu'], 2),
        'yu_weighted_actual_soc_rmb_mu': round(yu_actual_soc_mu, 2),
        'yu_weighted_actual_off_rmb_mu': round(yu_actual_off_mu, 2),
        'yu_weighted_actual_prof_rmb_mu': round(yu_actual_prof_mu, 2),
        'annual_social_saving_rmb_switch_to_ppo_social': round((yu_actual_soc_mu - ppo_soc['social_cost_rmb_mu']) * annual_mu, 0),
        'annual_fert_waste_saving_rmb': round((yu_actual_off_mu - ppo_soc['off_target_rmb_mu']) * annual_mu, 0),
        'pilot_profit_delta_rmb_mu_ppo_social_vs_agent': round(ppo_soc['agent_profit_rmb_mu'] - ppo_agt['agent_profit_rmb_mu'], 2),
        'pilot_profit_delta_rmb_mu_ppo_social_vs_yu_actual': round(ppo_soc['agent_profit_rmb_mu'] - yu_actual_prof_mu, 2),
    }

    for r in results:
        print(f"  {r['policy']:24s} | H={r['mean_height_m']:4.2f}m V={r['mean_speed_ms']:4.2f}m/s RPM={r['mean_disc_rpm']:6.1f} | Crop={r['crop_eff_pct']:5.1f}% Bund={r['bund_loss_pct']:5.1f}% Under={r['under_area_pct']:5.1f}% | SocCost={r['social_cost_rmb_mu']:6.2f}¥/亩 (Off={r['off_target_rmb_mu']:.2f} Over={r['over_fert_rmb_mu']:.2f} Under={r['under_loss_rmb_mu']:.2f} Op={r['op_cost_rmb_mu']:.2f}) | AgentProf={r['agent_profit_rmb_mu']:+6.2f}¥/亩", flush=True)
    print('DECOMP:', json.dumps(decomp, ensure_ascii=False, indent=2), flush=True)
    for s in irl_sweep:
        print(f"  theta={s['theta']:5.3f} -> best={s['best_policy']}", flush=True)

    out_p = OUT_DIR / 'yuxiaowei_rl_spreading_report.json'
    out_p.write_text(json.dumps({
        'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed_s': round(time.time() - t0, 1),
        'n_train_parcels': len(train_parcels),
        'eval_parcels': [{k: v for k, v in p.items() if k != 'wkt'} for p in eval_parcels],
        'training_curves': histories,
        'mujoco_500hz_comparison': results,
        'decomposition_and_annual_impact': decomp,
        'irl_theta_sweep': irl_sweep,
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    print('SAVED_OK', flush=True)

if __name__ == '__main__':
    main()
