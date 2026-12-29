"""Live WebSocket Cockpit for MuJoCo Fertilizer Spreading & Crop Spraying (Zero External CDN).

Adapted from Zhushan V5 (`zhushan_env/live_monitor_server.py`).
Run:
    PYTHONPATH=/data/agri_mujoco_sim OMP_NUM_THREADS=1 \
      python -m monitor.server --host 127.0.0.1 --port 8796
"""
from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from core import build_regular_bund_scene, build_pucheng_p08882283_scene, WindConfig
from fertilizer import FertilizerSpreadMuJoCoEnv, UniformSpreadPolicy, BundAwarePredictivePolicy
from spraying import CropSprayMuJoCoEnv, UniformSprayPolicy, DriftMitigationAdaptivePolicy, DropletConfig, CanopyProfile

STATIC_DIR = Path(__file__).resolve().parent / 'static'
app = FastAPI(title='Agri-MuJoCo Live Flight & Deposition Cockpit')


def _build_scene(scene_id: str, mode: str):
    can_h = 0.90 if mode == 'spray' else 0.0
    can_lai = 3.5 if mode == 'spray' else 0.0
    if scene_id == 'pucheng_P08882283':
        return build_pucheng_p08882283_scene(canopy_height_m=can_h, canopy_lai=can_lai)
    return build_regular_bund_scene(canopy_height_m=can_h, canopy_lai=can_lai)


@app.get('/', response_class=HTMLResponse)
async def index():
    return (STATIC_DIR / 'index.html').read_text(encoding='utf-8')


@app.websocket('/ws/sim')
async def ws_sim(websocket: WebSocket):
    await websocket.accept()
    stop_event = threading.Event()
    sim_thread: Optional[threading.Thread] = None
    active_env: Dict[str, Any] = {'env': None}
    loop = asyncio.get_running_loop()

    def push(payload: Dict[str, Any]):
        asyncio.run_coroutine_threadsafe(websocket.send_text(json.dumps(payload)), loop)

    def run_worker(cfg: Dict[str, Any]):
        mode = cfg.get('mode', 'spread')
        airframe = cfg.get('airframe', 'T100S')
        backend = cfg.get('backend', 'mujoco')
        policy_name = cfg.get('policy', 'adaptive')
        scene_id = cfg.get('scene_id', 'regular_5strip_bund2m')
        wind_ms = float(cfg.get('wind_speed_ms', 2.0))
        wind_dir = float(cfg.get('wind_dir_deg', 0.0))
        temp_c = float(cfg.get('temp_c', 28.0))
        rh_pct = float(cfg.get('rh_pct', 60.0))
        speed_mult = float(cfg.get('speed_mult', 4.0))

        scene = _build_scene(scene_id, mode)
        if mode == 'spread':
            env = FertilizerSpreadMuJoCoEnv(
                scene=scene, airframe=airframe, backend=backend,
                init_payload_kg=75.0, work_height_m=3.0, cruise_speed_ms=6.0, swath_m=8.0,
                wind_cfg=WindConfig(wind_speed_ms=wind_ms, wind_dir_deg=wind_dir),
                grid_cell_m=1.0,
            )
            pol = BundAwarePredictivePolicy(target_kg_per_mu=20.0, swath_m=8.0) if policy_name == 'adaptive' else UniformSpreadPolicy(target_kg_per_mu=20.0, swath_m=8.0)
        else:
            env = CropSprayMuJoCoEnv(
                scene=scene, airframe=airframe, backend=backend,
                init_tank_kg=75.0, work_height_m=3.0, cruise_speed_ms=4.5, swath_m=8.0,
                wind_cfg=WindConfig(wind_speed_ms=wind_ms, wind_dir_deg=wind_dir),
                droplet_cfg=DropletConfig(temp_c=temp_c, rh_pct=rh_pct),
                canopy=CanopyProfile(height_m=0.90, lai=3.5),
                grid_cell_m=1.0,
            )
            pol = DriftMitigationAdaptivePolicy(target_l_per_mu=2.5, swath_m=8.0) if policy_name == 'adaptive' else UniformSprayPolicy(target_l_per_mu=2.5, swath_m=8.0)

        active_env['env'] = env
        _, info = env.reset(seed=42)
        pol.reset(scene, info)

        push({
            'type': 'init',
            'mode': mode,
            'bounds': list(scene.bounds_xy),
            'crop_strips': scene.crop_strips,
            'bund_boxes': scene.bund_boxes,
            'nx': env.grid.nx,
            'ny': env.grid.ny,
        })

        step_i = 0
        while not stop_event.is_set():
            act = pol.act(env._last_obs_dict)
            _, _, term, trunc, info = env.step(act)
            step_i += 1
            if step_i % 3 == 0 or term or trunc:
                # Downsample heatmap to <=64x64 for silky-smooth WebSocket streaming
                dose = env.grid.density_kg_per_mu()
                stride = max(1, max(dose.shape) // 64)
                hm = np.round(dose[::stride, ::stride], 2).tolist()
                pts = env.cloud.pos[:180, :2].round(2).tolist() if env.cloud.pos.shape[0] else []
                gsum = env.grid.summarize(target_kg_per_mu=20.0 if mode == 'spread' else 2.5)
                frame = {
                    'type': 'frame',
                    'mode': mode,
                    't_s': round(info['t_s'], 1),
                    'pos': [round(float(x), 2) for x in info['pos']],
                    'vxy': round(float(info['vxy_ms']), 2),
                    'tilt_deg': round(float(info['tilt_deg']), 1),
                    'remain_kg': round(float(info['remain_kg']), 2),
                    'soc_pct': round(float(info['soc_pct']), 1),
                    'power_kw': round(float(info['power_kw']), 2),
                    'flow': round(float(info.get('flow_kg_s', info.get('flow_l_min', 0.0))), 2),
                    'rpm': round(float(info.get('disc_rpm', info.get('nozzle_rpm', 0.0))), 0),
                    'dv50_um': round(float(info.get('dv50_um', 0.0)), 1),
                    'crop_eff_pct': gsum['crop_efficiency_pct'],
                    'bund_loss_pct': gsum['bund_loss_pct'],
                    'off_target_pct': gsum['off_target_pct'],
                    'cv_pct': gsum['crop_cv_covered_pct'],
                    'evap_pct': env.cloud.canopy_summary()['evaporated_pct'] if mode == 'spray' else 0.0,
                    'airborne_xy': pts,
                    'heatmap': hm,
                    'done': bool(term or trunc),
                }
                push(frame)
                time.sleep(max(0.015, 0.3 / max(speed_mult, 0.5)))
            if term or trunc:
                push({'type': 'summary', 'summary': info.get('episode_summary', {})})
                break

    try:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)
            cmd = msg.get('cmd')
            if cmd == 'start':
                stop_event.set()
                if sim_thread and sim_thread.is_alive():
                    sim_thread.join(timeout=2.0)
                stop_event.clear()
                sim_thread = threading.Thread(target=run_worker, args=(msg,), daemon=True)
                sim_thread.start()
            elif cmd == 'stop':
                stop_event.set()
            elif cmd == 'update_params' and active_env['env'] is not None:
                e = active_env['env']
                if hasattr(e, 'set_live_params'):
                    kwargs = {}
                    for k in ('wind_speed_ms', 'wind_dir_deg', 'temp_c', 'rh_pct'):
                        if k in msg:
                            kwargs[k] = float(msg[k])
                    try:
                        e.set_live_params(**{k: v for k, v in kwargs.items() if k in e.set_live_params.__code__.co_varnames})
                    except Exception:
                        pass
    except WebSocketDisconnect:
        stop_event.set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8796)
    args = ap.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level='info')


if __name__ == '__main__':
    main()
