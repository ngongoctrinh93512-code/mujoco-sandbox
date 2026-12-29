import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import sys, time, json
import concurrent.futures
import numpy as np

sys.path.insert(0, '/data/bamboo_mujoco_sim')
from zhushan_env import env_gym

BASELINES = {
    'A0060_S0047': [(93.4, 12.6), (93.4, 12.6), (93.4, 12.6)],
    'A0058_S0002': [(93.4, 12.6), (93.4, 12.6), (93.4, 12.6)],
    'A0058_S0024': [(75.0, 12.6), (93.4, 12.6), (93.4, 12.6)],
    'A0058_S0132': [(60.0, 12.6), (75.0, 12.6), (93.4, 12.6)],
}

def run_profile(args):
    sid, sched, wind_ms, gust_ms = args
    t0 = time.time()
    env = env_gym.ZhushanSlingEnv(
        scene_id=sid, backend='mujoco', airframe='T100S',
        max_laps=8, wind_ms=wind_ms, gust_amp_ms=gust_ms,
        start_soc_pct=98.0, anti_swing=True,
    )
    q0, v0 = sched[0]
    env.reset(seed=42, options={'payload_kg': float(q0), 'start_soc_pct': 98.0})
    env.set_live_params(v_cruise_ms=float(v0))
    env._defer_lap_decision = True
    z = np.zeros(4, dtype=np.float32)

    ph_t, ph_wh, ph_sw, ph_clr = {}, {}, {}, {}
    lap_ptr = 1
    while True:
        ph = env._phase
        sub = ''
        if ph == 'DESCEND_HOOK_B': sub = ':' + env._hook_substage
        elif ph == 'SETTLE_RELEASE_A': sub = ':' + env._settle_substage
        elif ph == 'LAND_A': sub = ':' + env._land_substage
        key = ph + sub
        w0 = float(env._propulsion.energy_Wh)
        obs, _, term, trunc, info = env.step(z)
        dw = float(env._propulsion.energy_Wh) - w0
        ph_t[key] = ph_t.get(key, 0.0) + 0.05
        ph_wh[key] = ph_wh.get(key, 0.0) + dw
        ph_sw[key] = max(ph_sw.get(key, 0.0), float(obs[12]))
        ph_clr[key] = min(ph_clr.get(key, 999.0), float(obs[14]))
        if info.get('lap_completed') and env._pending_lap_decision and not (term or trunc):
            if lap_ptr < len(sched):
                qn, vn = sched[lap_ptr]
                lap_ptr += 1
                env._apply_lap_plan({'action': 'continue', 'payload_kg': float(qn), 'v_cruise_ms': float(vn)})
            else:
                env._apply_lap_plan({'action': 'swap_battery'})
        if term or trunc:
            break
    s = env._build_episode_summary(telemetry=[])
    tot_t = float(s['total_flight_s']) + float(env.tau_swap_s)
    pph = float(s['cum_profit_yuan']) / (tot_t / 3600.0)
    env.close()
    return {
        'sid': sid, 'wind': wind_ms, 'wall_s': round(time.time() - t0, 1),
        'n_laps': len(s['laps']), 'flight_s': round(float(s['total_flight_s']), 2),
        'end_soc': round(float(s['end_soc_pct']), 2), 'pph': round(pph, 2),
        'max_sw': round(float(s['loaded_max_swing_deg']), 2),
        'min_clr': round(float(s['min_clearance_m']), 2),
        'safe': bool(s['safety_passed']), 'n_viol': int(s['n_violations']),
        'ph_t': {k: round(v, 2) for k, v in ph_t.items()},
        'ph_wh': {k: round(v, 1) for k, v in ph_wh.items()},
        'ph_sw': {k: round(v, 2) for k, v in ph_sw.items()},
        'ph_clr': {k: round(v, 2) for k, v in ph_clr.items()},
    }

if __name__ == '__main__':
    jobs = []
    for sid, sched in BASELINES.items():
        jobs.append((sid, sched, 2.0, 0.5))
        jobs.append((sid, sched, 4.0, 1.0))

    t_all = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(run_profile, jobs))

    print(f'Done all 8 baselines in {time.time()-t_all:.1f}s')
    for r in res:
        print(f"\n=== {r['sid']} wind={r['wind']}m/s | pph={r['pph']} | flight={r['flight_s']}s | end_soc={r['end_soc']}% | sw={r['max_sw']}deg | clr={r['min_clr']}m | safe={r['safe']}/v={r['n_viol']} ===")
        for k in r['ph_t']:
            print(f"  {k:34s}: t={r['ph_t'][k]:6.2f}s ({r['ph_t'][k]/3:5.2f}/lap) | Wh={r['ph_wh'][k]:6.1f} | max_sw={r['ph_sw'][k]:5.2f} | min_clr={r['ph_clr'][k]:5.2f}")
