import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import sys, time
import concurrent.futures
import numpy as np

sys.path.insert(0, '/data/bamboo_mujoco_sim')
sys.path.insert(0, '/data/bamboo_mujoco_sim/zhushan_env/experiments/track2_lowlevel_trajectory')
from zhushan_env import env_gym
from lowlevel_policy import LowLevelTrajectoryController, PARAM_NAMES

SITES = ['A0060_S0047', 'A0058_S0002', 'A0058_S0024', 'A0058_S0132']

CONFIGS = {
    'base_12.6': None,
    'agile_A': np.array([16.8, 15.2, 20.5, 22.0, 35.0, 7.0, 45.0, 7.0, 0.25, 0.9, 1.0, 0.25, 0.25, 0.35, 0.9, 0.9]),
    'glide_B': np.array([16.5, 14.5, 21.5, 21.5, 45.0, 6.0, 65.0, 6.0, 0.55, 1.0, 1.0, 0.35, 0.35, 0.45, 1.0, 1.0]),
    'fast_C':  np.array([17.1, 16.0, 19.5, 21.0, 28.0, 8.0, 35.0, 8.0, 0.10, 0.8, 1.0, 0.15, 0.15, 0.30, 0.8, 1.0]),
}

def eval_1lap(args):
    sid, cname, theta, wind_ms, gust_ms = args
    env = env_gym.ZhushanSlingEnv(
        scene_id=sid, backend='mujoco', airframe='T100S',
        max_laps=1, wind_ms=wind_ms, gust_amp_ms=gust_ms,
        start_soc_pct=98.0, anti_swing=True,
    )
    obs, _ = env.reset(seed=42, options={'payload_kg': 93.4, 'start_soc_pct': 98.0})
    env.set_live_params(v_cruise_ms=12.6)
    env._defer_lap_decision = True
    ctrl = LowLevelTrajectoryController(theta, env._pad_A_pos, env._pad_B_pos) if theta is not None else None
    z = np.zeros(4, dtype=np.float32)
    ph_t = {}
    while True:
        ph = env._phase
        sub = ':' + env._settle_substage if ph == 'SETTLE_RELEASE_A' else (':' + env._hook_substage if ph == 'DESCEND_HOOK_B' else '')
        key = ph + sub
        act = ctrl.compute_action(env, obs) if ctrl is not None else z
        obs, _, term, trunc, info = env.step(act)
        ph_t[key] = ph_t.get(key, 0.0) + 0.05
        if info.get('lap_completed') and env._pending_lap_decision and not (term or trunc):
            env._apply_lap_plan({'action': 'swap_battery'})
        if term or trunc:
            break
    s = env._build_episode_summary(telemetry=[])
    lap = s['laps'][0] if s.get('laps') else {}
    env.close()
    return {
        'sid': sid, 'cfg': cname, 'wind': wind_ms,
        'lap_t': round(float(lap.get('lap_time_s', 0)), 2),
        'tot_t': round(float(s['total_flight_s']), 2),
        'dsoc': round(float(lap.get('lap_soc_drop_pp', 99)), 2),
        'end_soc': round(float(s['end_soc_pct']), 2),
        'sw': round(float(s['loaded_max_swing_deg']), 2),
        'clr': round(float(s['min_clearance_m']), 2),
        'safe': bool(s['safety_passed']), 'nv': int(s['n_violations']),
        'out_t': round(ph_t.get('CRUISE_TO_B', 0), 1),
        'in_t': round(ph_t.get('CLIMB_CRUISE_TO_A', 0), 1),
        'hook_t': round(ph_t.get('DESCEND_HOOK_B:APPROACH_HOVER', 0) + ph_t.get('DESCEND_HOOK_B:ALIGN_DWELL', 0), 1),
        'lift_t': round(ph_t.get('LIFT_OFF_B', 0), 1),
        'wait_t': round(ph_t.get('SETTLE_RELEASE_A:WAIT_SETTLE', 0), 1),
        'desc_t': round(ph_t.get('SETTLE_RELEASE_A:DESCEND_RELEASE', 0), 1),
    }

if __name__ == '__main__':
    jobs = [(sid, cname, theta, 2.0, 0.5) for sid in SITES for cname, theta in CONFIGS.items()]
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=16) as ex:
        res = list(ex.map(eval_1lap, jobs))
    print(f'16 smoke runs done in {time.time()-t0:.1f}s')
    for sid in SITES:
        print(f'\n=== {sid} (93.4kg, 1-lap, wind=2m/s) ===')
        for r in [x for x in res if x['sid'] == sid]:
            print(f"  {r['cfg']:10s}: lap={r['lap_t']:6.2f}s tot={r['tot_t']:6.2f}s | dsoc={r['dsoc']:5.2f}pp end={r['end_soc']:5.2f}% | sw={r['sw']:5.2f}deg clr={r['clr']:5.2f}m safe={r['safe']}/v={r['nv']} | out={r['out_t']} in={r['in_t']} hook={r['hook_t']} lift={r['lift_t']} wait={r['wait_t']} desc={r['desc_t']}")
