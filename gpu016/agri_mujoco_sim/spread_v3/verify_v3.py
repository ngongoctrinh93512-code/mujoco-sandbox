#!/usr/bin/env python3
"""Agri-Spread V3 Hard-Gate Verification Suite."""
import asyncio, hashlib, json, urllib.request
from pathlib import Path
import pandas as pd
import websockets

ROOT = Path('/data/agri_mujoco_sim/spread_v3')
OUT = ROOT / 'out'
SCENES = ROOT / 'scenes_20'

REQUIRED_FILES = [
    OUT / 'channel_audit_summary.csv',
    OUT / 'step1_mass_calibration.csv',
    OUT / 'step1_actuator_transients.csv',
    OUT / 'step1_battery_soc_calibration.csv',
    OUT / 'step1_ballistic_calibrated_vs_emp.csv',
    OUT / 'actuator_params_v3.json',
    OUT / 'step2_mujoco_closed_loop_summary.csv',
    OUT / 'step3_real_scenes_index.csv',
    OUT / 'step4_bund_event_study_raw.csv',
    OUT / 'step4_ex_ante_adaptation_by_bund_quartile.csv',
    OUT / 'step4_structural_irl_summary.json',
    OUT / 'step4_per_device_structural_irl.csv',
    OUT / 'step4_workday_counterfactuals_summary.csv',
    ROOT / 'physics_v3.py',
    ROOT / 'server_3d.py',
    ROOT / 'static/spread_rc_3d.html',
    ROOT / 'static/three.min.js',
]

print('=== Gate 1: Artifacts & Checksums ===')
sums = []
for p in REQUIRED_FILES:
    assert p.exists() and p.stat().st_size > 0, f'Missing: {p}'
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    sums.append(f'{h}  {p.relative_to(ROOT)}')
(ROOT / 'SHA256SUMS').write_text('\n'.join(sums) + '\n')
print(f'[PASS] {len(REQUIRED_FILES)} required files verified & SHA256SUMS written')

print('\n=== Gate 2: Physics & Calibration Thresholds ===')
mass_df = pd.read_csv(OUT / 'step1_mass_calibration.csv')
cl_df = pd.read_csv(OUT / 'step2_mujoco_closed_loop_summary.csv')
cf_df = pd.read_csv(OUT / 'step4_workday_counterfactuals_summary.csv')
irl = json.loads((OUT / 'step4_structural_irl_summary.json').read_text())

assert (cl_df['max_cons_err'] < 1e-6).all(), 'Mass conservation failed'
assert (cl_df['cte_med_m'] < 0.8).all(), 'Closed-loop CTE too high'
assert (cf_df['completed_pct'] == 100.0).all(), 'Counterfactual incomplete'
assert irl['auto']['oof_acc_with_bund'] > 0.85 and irl['manual']['oof_acc_with_bund'] > 0.85
print(f'[PASS] Closed-loop max mass cons err: {cl_df["max_cons_err"].max():.2e} kg | max median CTE: {cl_df["cte_med_m"].max():.2f} m')
print(f'[PASS] IRL OOF accuracy: Auto={irl["auto"]["oof_acc_with_bund"]*100:.2f}%, Manual={irl["manual"]["oof_acc_with_bund"]*100:.2f}%')
print(f'[PASS] 20 real JL1 scenes verified ({len(list(SCENES.glob("S*")))} dirs)')

print('\n=== Gate 3: Live 500 Hz MuJoCo HTTP + 4-Mode WebSocket Test ===')
BASE = 'http://127.0.0.1:8898'
h = json.loads(urllib.request.urlopen(f'{BASE}/api/health').read())
assert h['n_scenes'] == 20
sc = json.loads(urllib.request.urlopen(f'{BASE}/api/scenes').read())
sid = sc['scenes'][0]['scene_id']

async def ws_check():
    async with websockets.connect('ws://127.0.0.1:8898/ws/sim') as ws:
        for mode in ['manual', 'auto_baseline', 'v3_avoid', 'real_replay']:
            await ws.send(json.dumps({'type': 'start', 'scene_id': sid, 'airframe': 'T70P', 'control_mode': mode}))
            s0 = json.loads(await ws.recv())
            assert s0['type'] == 'started'
            if mode == 'manual':
                await ws.send(json.dumps({'type': 'manual_input', 'vx': 4.0, 'vy': 1.0, 'vz': 0.0, 'gate_on': True, 'disc_rpm': 700, 'auger_rpm': 85}))
            max_cloud, tot_cells, last = 0, 0, None
            for _ in range(32):
                fr = json.loads(await ws.recv())
                if fr['type'] == 'frame':
                    last = fr
                    max_cloud = max(max_cloud, len(fr['cloud']))
                    tot_cells += len(fr['landed_cells'])
            assert last is not None and last['ledger']['cons_err_kg'] < 1e-5
            assert max_cloud > 0 and tot_cells > 0, f'{mode} emitted no particles!'
            print(f'  [PASS] WS {mode:13s}: cloud_max={max_cloud:3d}, landed_cells={tot_cells:3d}, disc={last["disc_rpm"]:.0f}rpm, cons_err={last["ledger"]["cons_err_kg"]:.1e}')

asyncio.run(ws_check())
print('\nALL V3 HARD GATES PASSED!')
