#!/usr/bin/env python3
"""Spread-V3: Zhushan-Grade 3D DJI RC Plus Interactive Fertilizer Spreading Simulator Server.
Powered by FastAPI + WebSocket + Real 500 Hz MuJoCo (SpreadMuJoCoV3) + Real JL1 z18 Farmland Scenes.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import mujoco
import numpy as np
import pandas as pd
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from scipy.ndimage import distance_transform_edt
import uvicorn

ROOT = Path('/data/agri_mujoco_sim/spread_v3')
SCENES_DIR = ROOT / 'scenes_20'
STATIC_DIR = ROOT / 'static'
OUT_DIR = ROOT / 'out'

sys.path.insert(0, '/data/agri_mujoco_sim')
sys.path.insert(0, str(ROOT))

from physics_v3 import SpreadMuJoCoV3
from step4b_workday_counterfactuals import generate_field_lawnmower

app = FastAPI(title='Agri-Spread V3 — 1:1 DJI RC Plus 3D MuJoCo Simulator')

_SCENE_CACHE: Dict[str, Dict[str, Any]] = {}


def load_scene_data(scene_id: str) -> Dict[str, Any]:
    if scene_id in _SCENE_CACHE:
        return _SCENE_CACHE[scene_id]
    sdir = SCENES_DIR / scene_id
    if not (sdir / 'meta.json').exists():
        raise FileNotFoundError(f'Unknown scene_id: {scene_id}')
    meta = json.loads((sdir / 'meta.json').read_text())
    npz = np.load(sdir / 'grid.npz')
    scene_class = npz['scene_class']
    in_field = npz['in_field']
    cell_m = float(meta['cell_m'])
    non_crop = (scene_class != 1)
    dist_nc = distance_transform_edt(~non_crop).astype(np.float32) * cell_m
    is_bund = (scene_class == 2) | (scene_class == 3)
    dist_bd = distance_transform_edt(~is_bund).astype(np.float32) * cell_m
    real_flights = json.loads((sdir / 'real_flights.json').read_text()) if (sdir / 'real_flights.json').exists() else []
    bundle = {
        'meta': meta,
        'scene_class': scene_class,
        'in_field': in_field,
        'dist_nc': dist_nc,
        'dist_bd': dist_bd,
        'real_flights': real_flights,
    }
    _SCENE_CACHE[scene_id] = bundle
    return bundle


def get_scenes_index() -> List[Dict[str, Any]]:
    idx_path = SCENES_DIR / 'index.json'
    if not idx_path.exists():
        return []
    metas = json.loads(idx_path.read_text())
    # Attach counterfactual results per scene if available
    cf_path = OUT_DIR / 'step4_workday_counterfactuals_by_scene.csv'
    cf_map: Dict[str, List[Dict[str, Any]]] = {}
    if cf_path.exists():
        df = pd.read_csv(cf_path)
        for sid, g in df.groupby('scene_id'):
            cf_map[str(sid)] = g.to_dict('records')
    out = []
    for m in metas:
        m2 = dict(m)
        m2['counterfactuals'] = cf_map.get(m['scene_id'], [])
        out.append(m2)
    return out


@app.get('/')
async def index_page():
    html_p = STATIC_DIR / 'spread_rc_3d.html'
    if not html_p.exists():
        return HTMLResponse('<h1>spread_rc_3d.html not built yet</h1>', status_code=503)
    return FileResponse(html_p, media_type='text/html; charset=utf-8')


@app.get('/static/{filename}')
async def serve_static(filename: str):
    fp = (STATIC_DIR / filename).resolve()
    if not str(fp).startswith(str(STATIC_DIR.resolve())) or not fp.exists():
        return JSONResponse({'error': 'not found'}, status_code=404)
    return FileResponse(fp)


@app.get('/api/health')
async def health():
    return {
        'engine': 'Agri-Spread V3 MuJoCo 500Hz',
        'mujoco_version': mujoco.__version__,
        'n_scenes': len(get_scenes_index()),
        'modes': ['manual', 'auto_baseline', 'v3_avoid', 'real_replay'],
        'airframes': ['T100S', 'T70P', 'T60'],
    }


@app.get('/api/scenes')
async def api_scenes():
    return {'scenes': get_scenes_index()}


@app.get('/api/scene/{scene_id}/ortho.jpg')
async def api_ortho(scene_id: str):
    fp = SCENES_DIR / scene_id / 'ortho.jpg'
    if not fp.exists():
        return JSONResponse({'error': 'not found'}, status_code=404)
    return FileResponse(fp, media_type='image/jpeg')


@app.get('/api/scene/{scene_id}/bund_overlay.png')
async def api_bund_overlay(scene_id: str):
    fp = SCENES_DIR / scene_id / 'bund_overlay.png'
    if not fp.exists():
        return JSONResponse({'error': 'not found'}, status_code=404)
    return FileResponse(fp, media_type='image/png')


@app.get('/api/scene/{scene_id}/bundle')
async def api_scene_bundle(scene_id: str):
    b = load_scene_data(scene_id)
    # Return compact flight previews (10 Hz tracks) + pre-generated auto lawnmower route
    wps = generate_field_lawnmower(b['in_field'], b['meta']['bounds_enu'], float(b['meta']['cell_m']), 6.5, margin_m=1.2)
    cf_path = OUT_DIR / 'step4_workday_counterfactuals_by_scene.csv'
    cf_rows = []
    if cf_path.exists():
        df = pd.read_csv(cf_path)
        cf_rows = df[df['scene_id'] == scene_id].to_dict('records')
    return {
        'meta': b['meta'],
        'auto_route': [[round(x, 2), round(y, 2), int(on)] for x, y, on in wps],
        'real_flights': [
            {
                'fid': f['fid'], 'drone_type': f['drone_type'], 'mode': f['mode'],
                'work_date': f['work_date'], 'swath_m': f['swath_m'],
                'n_points': len(f['rows']),
                'track_xy': [[r[1], r[2], r[5]] for r in f['rows'][::2]],
            }
            for f in b['real_flights'][:8]
        ],
        'counterfactuals': cf_rows,
    }


@app.get('/api/benchmarks')
async def api_benchmarks():
    def read_csv_safe(name):
        p = OUT_DIR / name
        if not p.exists():
            return []
        return pd.read_csv(p).replace({np.nan: None}).to_dict('records')

    irl_p = OUT_DIR / 'step4_structural_irl_summary.json'
    irl_data = json.loads(irl_p.read_text()) if irl_p.exists() else {}
    return {
        'mass_calibration': read_csv_safe('step1_mass_calibration.csv'),
        'battery_calibration': read_csv_safe('step1_battery_soc_calibration.csv'),
        'ballistic_vs_emp': read_csv_safe('step1_ballistic_calibrated_vs_emp.csv'),
        'closed_loop_summary': read_csv_safe('step2_mujoco_closed_loop_summary.csv'),
        'event_study_raw': read_csv_safe('step4_bund_event_study_raw.csv'),
        'ex_ante_quartiles': read_csv_safe('step4_ex_ante_adaptation_by_bund_quartile.csv'),
        'counterfactual_summary': read_csv_safe('step4_workday_counterfactuals_summary.csv'),
        'structural_irl': irl_data,
    }


class LiveSpreadSession:
    """Real-time 500 Hz MuJoCo spreading session streamed over WebSocket."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.scene_id = str(cfg.get('scene_id', 'S01_T70P_manual_36232_18316'))
        self.bundle = load_scene_data(self.scene_id)
        self.meta = self.bundle['meta']
        self.scene_class = self.bundle['scene_class']
        self.in_field = self.bundle['in_field']
        self.dist_nc = self.bundle['dist_nc']
        self.dist_bd = self.bundle['dist_bd']
        self.bounds_enu = self.meta['bounds_enu']
        self.xmin, self.xmax, self.ymin, self.ymax = map(float, self.bounds_enu)
        self.cell_m = float(self.meta['cell_m'])
        self.ny, self.nx = self.scene_class.shape

        self.airframe = str(cfg.get('airframe', self.meta.get('airframe', 'T70P')))
        if self.airframe not in ('T100S', 'T70P', 'T60'):
            self.airframe = 'T70P'
        self.control_mode = str(cfg.get('control_mode', 'manual'))  # manual / auto_baseline / v3_avoid / real_replay
        self.swath_m = float(np.clip(cfg.get('swath_m', 6.2), 3.5, 10.0))
        self.target_dose = float(np.clip(cfg.get('target_dose', 20.0), 8.0, 50.0))
        self.wind_ms = float(np.clip(cfg.get('wind_ms', 1.5), 0.0, 10.0))
        self.wind_dir_deg = float(cfg.get('wind_dir_deg', 35.0))
        self.sim_speed = float(np.clip(cfg.get('sim_speed', 1.0), 0.25, 3.0))
        self.paused = False

        # Manual pilot state (updated asynchronously from keyboard/sticks)
        self.man_vx = 0.0
        self.man_vy = 0.0
        self.man_vz = 0.0
        self.man_yaw = 0.0
        self.man_h = 4.0
        self.man_gate = False
        self.man_disc_rpm = 750.0 if self.control_mode == 'manual' else 1000.0
        self.man_auger_rpm = 95.0

        # Real-flight replay index
        self.replay_flight_idx = int(cfg.get('flight_idx', 0))
        self.replay_cursor = 0
        self.replay_rows: List[List[float]] = []

        self.reset_sim()

    def reset_sim(self) -> None:
        self.wps = generate_field_lawnmower(self.in_field, self.bounds_enu, self.cell_m, self.swath_m, margin_m=1.2)
        self.wp_i = 1
        phys_mode = 'manual' if self.control_mode == 'manual' else 'auto'
        init_m = 75.0 if self.airframe == 'T100S' else (60.0 if self.airframe == 'T70P' else 48.0)
        self.init_m = init_m
        self.sim = SpreadMuJoCoV3(
            airframe=self.airframe, mode=phys_mode,
            init_payload_kg=init_m, init_soc_pct=96.0,
            wind_speed_ms=self.wind_ms, wind_dir_deg=self.wind_dir_deg, gust_amp_ms=0.2,
            parcels_per_step=80, seed=42,
        )
        # Pick clean starting position
        fls = self.bundle['real_flights']
        if fls:
            f0 = fls[self.replay_flight_idx % len(fls)]
            self.replay_rows = f0['rows']
            self.replay_meta = {k: f0[k] for k in ('fid', 'drone_type', 'mode', 'work_date', 'swath_m')}
        else:
            self.replay_rows = []
            self.replay_meta = {}
        self.replay_cursor = 0
        if self.replay_rows:
            first_on = next((i for i, r in enumerate(self.replay_rows) if r[5] == 1), 0)
            self.replay_cursor = max(0, first_on - 1)

        if self.control_mode == 'real_replay' and self.replay_rows:
            r0 = self.replay_rows[self.replay_cursor]
            start_pos = (float(r0[1]), float(r0[2]), max(2.5, float(r0[3])))
        elif self.wps:
            start_pos = (float(self.wps[0][0]), float(self.wps[0][1]), 4.2)
        else:
            start_pos = (0.5 * (self.xmin + self.xmax), 0.5 * (self.ymin + self.ymax), 4.2)

        self.man_h = start_pos[2]
        self.sim.reset(pos_xyz=start_pos, init_payload_kg=init_m, init_soc_pct=96.0)
        # Heatmap coarse grid (1.0m resolution for ultra-fast WebSocket streaming!)
        self.dep_cell_m = 1.0
        self.dnx = max(4, int(math.ceil((self.xmax - self.xmin) / self.dep_cell_m)))
        self.dny = max(4, int(math.ceil((self.ymax - self.ymin) / self.dep_cell_m)))
        self.dep_fine = np.zeros((self.ny, self.nx), dtype=np.float64)
        self.dep_coarse = np.zeros((self.dny, self.dnx), dtype=np.float64)
        self.total_discharged = 0.0
        self.mission_done = False

    def step_tick(self) -> Dict[str, Any]:
        cur = self.sim.mj_data.qpos[0:3].copy()
        cur_v = self.sim.mj_data.qvel[0:3].copy()

        # Auto-refill in continuous demo if empty
        if self.sim.feed.remain_kg < 1.0 and self.control_mode != 'manual':
            self.sim.feed.reset(init_mass_kg=self.init_m)
            self.sim.cloud.reset()
            self.sim.total_landed_kg = 0.0

        gate_on = False
        disc_cmd = 1000.0
        auger_cmd: Optional[float] = None
        dose_cmd: Optional[float] = self.target_dose
        v_des = np.zeros(3)
        p_des = cur.copy()
        yaw_des = self.man_yaw

        if self.control_mode == 'manual':
            self.man_h = float(np.clip(self.man_h + self.man_vz * 0.1, 2.0, 12.0))
            v_des = np.array([self.man_vx, self.man_vy, np.clip((self.man_h - cur[2]) * 2.0, -3.0, 3.0)])
            p_des = cur + v_des * 0.1
            p_des[0] = float(np.clip(p_des[0], self.xmin + 2.0, self.xmax - 2.0))
            p_des[1] = float(np.clip(p_des[1], self.ymin + 2.0, self.ymax - 2.0))
            p_des[2] = self.man_h
            gate_on = bool(self.man_gate)
            disc_cmd = float(self.man_disc_rpm)
            auger_cmd = float(self.man_auger_rpm)
            dose_cmd = None
            if math.hypot(self.man_vx, self.man_vy) > 0.5:
                self.man_yaw = math.atan2(self.man_vy, self.man_vx)
            yaw_des = self.man_yaw

        elif self.control_mode == 'real_replay' and self.replay_rows:
            idx = min(self.replay_cursor, len(self.replay_rows) - 1)
            row = self.replay_rows[idx]
            nxt = self.replay_rows[min(idx + 1, len(self.replay_rows) - 1)]
            # rows are 5 Hz (0.2s), so advance 1 row every 2 ticks (0.1s)
            tx, ty, th = float(row[1]), float(row[2]), float(np.clip(row[3], 2.0, 16.0))
            dx, dy = nxt[1] - row[1], nxt[2] - row[2]
            v_des = np.array([dx / 0.2, dy / 0.2, np.clip((th - cur[2]) * 2.0, -3.0, 3.0)])
            p_des = np.array([tx, ty, th])
            if math.hypot(dx, dy) > 0.15:
                yaw_des = math.atan2(dy, dx)
                self.man_yaw = yaw_des
            gate_on = bool(row[5] == 1)
            disc_cmd = float(np.clip(row[6], 0.0, 1300.0)) if row[6] > 50 else 800.0
            auger_cmd = float(np.clip(row[7], 0.0, 450.0)) if gate_on else 0.0
            dose_cmd = None
            if self.sim.step_count % 2 == 1:
                self.replay_cursor += 1
            if self.replay_cursor >= len(self.replay_rows):
                self.mission_done = True
                gate_on = False

        else:
            # auto_baseline OR v3_avoid
            if self.wp_i >= len(self.wps):
                self.mission_done = True
                v_des = np.zeros(3)
                p_des = cur.copy()
                gate_on = False
                disc_cmd = 0.0
            else:
                tx, ty, seg_on = self.wps[self.wp_i]
                dx, dy = tx - cur[0], ty - cur[1]
                dist_xy = math.hypot(dx, dy)
                if dist_xy < 1.8:
                    self.wp_i += 1
                    if self.wp_i < len(self.wps):
                        tx, ty, seg_on = self.wps[self.wp_i]
                        dx, dy = tx - cur[0], ty - cur[1]
                        dist_xy = math.hypot(dx, dy)
                ux, uy = dx / max(dist_xy, 1e-6), dy / max(dist_xy, 1e-6)
                yaw_des = math.atan2(uy, ux)
                self.man_yaw = yaw_des

                h_cmd = 4.5 if self.control_mode == 'auto_baseline' else 4.2
                v_nom = 7.0 if self.control_mode == 'auto_baseline' else 6.4
                disc_cmd = 1000.0 if self.control_mode == 'auto_baseline' else 950.0
                gate_on = bool(seg_on)
                dose_cmd = self.target_dose

                if seg_on and self.control_mode == 'v3_avoid':
                    lx, ly = cur[0] + ux * 2.5, cur[1] + uy * 2.5
                    c_ix = int(np.clip(math.floor((cur[0] - self.xmin) / self.cell_m), 0, self.nx - 1))
                    c_iy = int(np.clip(math.floor((cur[1] - self.ymin) / self.cell_m), 0, self.ny - 1))
                    l_ix = int(np.clip(math.floor((lx - self.xmin) / self.cell_m), 0, self.nx - 1))
                    l_iy = int(np.clip(math.floor((ly - self.ymin) / self.cell_m), 0, self.ny - 1))
                    d_nc = min(float(self.dist_nc[c_iy, c_ix]), float(self.dist_nc[l_iy, l_ix]))
                    cur_cls = int(self.scene_class[c_iy, c_ix])
                    ah_cls = int(self.scene_class[l_iy, l_ix])
                    prox = float(np.clip((4.2 - d_nc) / 3.5, 0.0, 1.0))
                    disc_cmd = 950.0 - 370.0 * prox
                    h_cmd = 4.2 - 1.2 * prox
                    if cur_cls in (2, 3) and ah_cls in (2, 3):
                        dose_cmd = self.target_dose * 0.35
                    else:
                        dose_cmd = self.target_dose * (1.0 - 0.12 * prox)

                v_mag = v_nom if seg_on else min(v_nom * 0.85, 5.5)
                if dist_xy < 4.5:
                    v_mag = min(v_mag, max(2.0, dist_xy * 1.1))
                v_des = np.array([ux * v_mag, uy * v_mag, np.clip((h_cmd - cur[2]) * 1.6, -2.5, 2.5)])
                dv = v_des - cur_v
                dv_xy = math.hypot(dv[0], dv[1])
                if dv_xy > 0.38:
                    dv[0] *= 0.38 / dv_xy; dv[1] *= 0.38 / dv_xy
                v_des = cur_v + dv
                p_des = cur + v_des * 0.1
                p_des[2] = float(np.clip(cur[2] + v_des[2] * 0.1, 2.2, 12.0))

        st = self.sim.step_control(
            pos_des=p_des, vel_des=v_des, yaw_des=yaw_des,
            gate_on=gate_on, disc_rpm_cmd=disc_cmd,
            auger_rpm_cmd=auger_cmd, dose_kg_per_mu=dose_cmd,
            swath_m=self.swath_m, emit_particles=True,
        )
        self.total_discharged += st['discharged_step_kg']

        # Accumulate landed granules into fine & coarse deposition grids
        lxy, lm = st['landed_xy'], st['landed_m']
        changed_cells = []
        if len(lm):
            ix = np.floor((lxy[:, 0] - self.xmin) / self.cell_m).astype(np.int32)
            iy = np.floor((lxy[:, 1] - self.ymin) / self.cell_m).astype(np.int32)
            ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
            np.add.at(self.dep_fine, (iy[ok], ix[ok]), lm[ok])

            cix = np.floor((lxy[:, 0] - self.xmin) / self.dep_cell_m).astype(np.int32)
            ciy = np.floor((lxy[:, 1] - self.ymin) / self.dep_cell_m).astype(np.int32)
            cok = (cix >= 0) & (cix < self.dnx) & (ciy >= 0) & (ciy < self.dny)
            np.add.at(self.dep_coarse, (ciy[cok], cix[cok]), lm[cok])
            # Report unique updated coarse cells (dose in kg/mu + class: 0=out, 1=crop, 2=bund)
            u_pairs = set(zip(cix[cok].tolist(), ciy[cok].tolist()))
            c_mu = (self.dep_cell_m ** 2) / 666.66667
            for ux_i, uy_i in u_pairs:
                fx = min(self.nx - 1, int(ux_i * 2))
                fy = min(self.ny - 1, int(uy_i * 2))
                cls_v = int(self.scene_class[fy, fx])
                changed_cells.append([ux_i, uy_i, round(float(self.dep_coarse[uy_i, ux_i] / c_mu), 1), cls_v])

        # Compute live ledger metrics
        crop_m = (self.scene_class == 1)
        bund_m = (self.scene_class == 2) | (self.scene_class == 3)
        out_m = (self.scene_class == 0)
        landed = float(self.dep_fine.sum())
        crop_kg = float(self.dep_fine[crop_m].sum())
        bund_kg = float(self.dep_fine[bund_m].sum())
        out_kg = float(self.dep_fine[out_m].sum())
        denom = max(landed, 1e-6)
        cell_mu = (self.cell_m ** 2) / 666.66667
        crop_doses = self.dep_fine[crop_m] / cell_mu
        cov_frac = float(np.mean(crop_doses >= 0.5 * self.target_dose) * 100.0) if landed > 0.1 else 0.0
        # Live bund proximity alert under drone
        u_ix = int(np.clip(math.floor((st['pos'][0] - self.xmin) / self.cell_m), 0, self.nx - 1))
        u_iy = int(np.clip(math.floor((st['pos'][1] - self.ymin) / self.cell_m), 0, self.ny - 1))
        d_bund_now = float(self.dist_bd[u_iy, u_ix])
        cls_now = int(self.scene_class[u_iy, u_ix])

        # Sample up to 180 airborne 3D granules for crisp 60 FPS particle rendering
        cloud_pts = []
        if self.sim.cloud.n_airborne > 0:
            step_c = max(1, self.sim.cloud.n_airborne // 180)
            cloud_pts = np.round(self.sim.cloud.pos[::step_c], 2).tolist()

        # Optional ghost drone position (real pilot shadow on same field!)
        ghost = None
        if self.replay_rows and self.control_mode != 'real_replay':
            g_idx = min(int(self.sim.step_count // 2), len(self.replay_rows) - 1)
            gr = self.replay_rows[g_idx]
            ghost = [round(float(gr[1]), 2), round(float(gr[2]), 2), round(float(np.clip(gr[3], 2.0, 15.0)), 2), int(gr[5])]

        return {
            'type': 'frame',
            't_s': round(st['t_s'], 2),
            'mode': self.control_mode,
            'airframe': self.airframe,
            'pos': [round(float(x), 2) for x in st['pos']],
            'vel': [round(float(x), 2) for x in st['vel']],
            'vxy': round(float(np.linalg.norm(st['vel'][:2])), 2),
            'euler_deg': [round(float(x), 1) for x in st['euler_deg']],
            'tilt_deg': round(float(st['tilt_deg']), 1),
            'gate_on': bool(gate_on),
            'disc_rpm': round(float(st['disc_rpm']), 0),
            'auger_rpm': round(float(st['auger_rpm']), 1),
            'flow_kg_s': round(float(st['flow_kg_s']), 3),
            'remain_kg': round(float(st['remain_kg']), 2),
            'init_kg': round(float(self.init_m), 1),
            'soc_pct': round(float(st['soc_pct']), 1),
            'power_kw': round(float(st['power_kw']), 2),
            'd_bund_m': round(d_bund_now, 1),
            'under_class': cls_now,  # 0=outside, 1=crop, 2=bund, 3=road
            'ledger': {
                'discharged_kg': round(self.total_discharged, 2),
                'landed_kg': round(landed, 2),
                'crop_eff_pct': round(crop_kg / denom * 100.0, 1) if landed > 0.05 else 100.0,
                'bund_loss_kg': round(bund_kg, 2),
                'bund_loss_pct': round(bund_kg / denom * 100.0, 1) if landed > 0.05 else 0.0,
                'outside_loss_pct': round(out_kg / denom * 100.0, 1) if landed > 0.05 else 0.0,
                'waste_rmb': round((bund_kg + out_kg) * 3.4, 2),
                'crop_cov_pct': round(cov_frac, 1),
                'cons_err_kg': float(f"{st['mass_conservation_err_kg']:.2e}"),
            },
            'cloud': cloud_pts,
            'landed_cells': changed_cells,
            'ghost': ghost,
            'done': bool(self.mission_done),
        }


@app.websocket('/ws/sim')
async def ws_sim(ws: WebSocket):
    await ws.accept()
    session: Optional[LiveSpreadSession] = None
    running = True

    async def recv_loop():
        nonlocal session, running
        try:
            while running:
                raw = await ws.receive_text()
                msg = json.loads(raw)
                act = msg.get('type', '')
                if act == 'start':
                    session = LiveSpreadSession(msg)
                    await ws.send_json({
                        'type': 'started',
                        'scene_id': session.scene_id,
                        'bounds_enu': session.bounds_enu,
                        'dnx': session.dnx, 'dny': session.dny, 'dep_cell_m': session.dep_cell_m,
                        'mode': session.control_mode,
                        'airframe': session.airframe,
                        'wps': [[round(x, 2), round(y, 2), int(on)] for x, y, on in session.wps],
                        'replay_meta': session.replay_meta,
                    })
                elif session is not None:
                    if act == 'manual_input':
                        session.man_vx = float(np.clip(msg.get('vx', 0.0), -11.0, 11.0))
                        session.man_vy = float(np.clip(msg.get('vy', 0.0), -11.0, 11.0))
                        session.man_vz = float(np.clip(msg.get('vz', 0.0), -3.5, 3.5))
                        if 'gate_on' in msg:
                            session.man_gate = bool(msg['gate_on'])
                        if 'disc_rpm' in msg:
                            session.man_disc_rpm = float(np.clip(msg['disc_rpm'], 400.0, 1300.0))
                        if 'auger_rpm' in msg:
                            session.man_auger_rpm = float(np.clip(msg['auger_rpm'], 20.0, 350.0))
                    elif act == 'set_mode':
                        m = str(msg.get('mode', 'manual'))
                        if m in ('manual', 'auto_baseline', 'v3_avoid', 'real_replay'):
                            session.control_mode = m
                            session.sim.mode = 'manual' if m == 'manual' else 'auto'
                            session.sim.feed.cfg.mode = session.sim.mode
                    elif act == 'update_params':
                        if 'wind_ms' in msg or 'wind_dir_deg' in msg:
                            session.wind_ms = float(np.clip(msg.get('wind_ms', session.wind_ms), 0.0, 10.0))
                            session.wind_dir_deg = float(msg.get('wind_dir_deg', session.wind_dir_deg))
                            session.sim.set_wind(session.wind_ms, session.wind_dir_deg, 0.2)
                        if 'sim_speed' in msg:
                            session.sim_speed = float(np.clip(msg['sim_speed'], 0.25, 3.0))
                        if 'target_dose' in msg:
                            session.target_dose = float(np.clip(msg['target_dose'], 8.0, 50.0))
                        if 'paused' in msg:
                            session.paused = bool(msg['paused'])
                    elif act == 'reset':
                        session.reset_sim()
                        await ws.send_json({'type': 'reset_ok'})
        except WebSocketDisconnect:
            running = False
        except Exception as exc:
            print('WS recv err:', type(exc).__name__, exc, flush=True)
            running = False

    recv_task = asyncio.create_task(recv_loop())
    try:
        while running:
            t0 = time.monotonic()
            if session is not None and not session.paused:
                frame = session.step_tick()
                await ws.send_json(frame)
                dt_target = 0.1 / max(session.sim_speed, 0.25)
            else:
                dt_target = 0.05
            elapsed = time.monotonic() - t0
            await asyncio.sleep(max(0.01, dt_target - elapsed))
    except Exception:
        pass
    finally:
        running = False
        recv_task.cancel()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8898)
    args = ap.parse_args()
    print(f'Agri-Spread V3 MuJoCo {mujoco.__version__} Server -> http://{args.host}:{args.port}/', flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level='warning')
