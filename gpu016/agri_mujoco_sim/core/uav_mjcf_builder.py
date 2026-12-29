"""Dynamic MuJoCo MJCF world builder for Agricultural UAVs (Fertilizer Spreading & Crop Spraying).

Builds a self-contained runnable MuJoCo 3D model featuring:
  - Paddy / agricultural terrain + raised field bunds (visual + collision geoms)
  - Coaxial-quad agricultural UAV (T100S / T100 / T60 / T50) with 6-DOF freejoint
  - Separate variable-mass payload body (payload_mass_body) whose mass and diagonal
    inertia are dynamically updated during flight via update_payload_mass_in_mj()
  - Spinning centrifugal spreader disc (spreader_disc hinge joint) or rotary nozzle boom sites
  - 4 generalized force/torque actuators (act_fz, act_tx, act_ty, act_tz) + disc velocity motor
  - Multi-angle cameras (cam_overview, cam_chase, cam_topdown)
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from .airframes import get_airframe_spec


def _fmt(vals: Sequence[float]) -> str:
    return ' '.join(f'{float(v):.5f}' for v in vals)


def build_agri_uav_mjcf(
    airframe: str = 'T100S',
    mode: str = 'spread',
    init_payload_kg: float = 50.0,
    spawn_xyz: Sequence[float] = (0.0, 0.0, 0.65),
    field_bounds: Tuple[float, float, float, float] = (-70.0, 70.0, -70.0, 70.0),
    bund_boxes: Optional[List[Tuple[float, float, float, float, float]]] = None,
    crop_strips: Optional[List[Tuple[float, float, float, float]]] = None,
    canopy_height_m: float = 0.0,
    timestep: float = 0.002,
    out_xml_path: Optional[str] = None,
) -> str:
    """Generate a MuJoCo MJCF XML string (and optionally write to out_xml_path)."""
    spec = get_airframe_spec(airframe)
    m_empty = float(spec['empty_kg'])
    m_pay = max(0.05, float(init_payload_kg))
    ix, iy, iz = spec['inertia_empty_diag']
    arm = float(spec['arm_length_m'])
    r_rot = float(spec['rotor_radius_m'])

    xmin, xmax, ymin, ymax = field_bounds
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    half_x = max(80.0, 0.5 * (xmax - xmin) + 40.0)
    half_y = max(80.0, 0.5 * (ymax - ymin) + 40.0)

    root = ET.Element('mujoco', {'model': f'agri_{mode}_{airframe}'})
    ET.SubElement(root, 'compiler', {'angle': 'radian', 'coordinate': 'local', 'inertiafromgeom': 'false'})
    ET.SubElement(root, 'option', {
        'timestep': f'{timestep:.6f}',
        'gravity': '0 0 -9.81',
        'integrator': 'RK4',
        'density': '1.225',
        'viscosity': '1.81e-5',
    })

    visual = ET.SubElement(root, 'visual')
    ET.SubElement(visual, 'global', {'offwidth': '1280', 'offheight': '720'})
    ET.SubElement(visual, 'headlight', {'diffuse': '0.65 0.65 0.65', 'ambient': '0.35 0.35 0.35', 'specular': '0.1 0.1 0.1'})

    asset = ET.SubElement(root, 'asset')
    ET.SubElement(asset, 'texture', {
        'name': 'skybox', 'type': 'skybox', 'builtin': 'gradient',
        'rgb1': '0.52 0.72 0.92', 'rgb2': '0.92 0.96 0.99', 'width': '256', 'height': '256',
    })
    ET.SubElement(asset, 'texture', {
        'name': 'ground_tex', 'type': '2d', 'builtin': 'checker',
        'rgb1': '0.28 0.36 0.22', 'rgb2': '0.24 0.32 0.19', 'width': '512', 'height': '512', 'mark': 'none',
    })
    ET.SubElement(asset, 'material', {'name': 'ground_mat', 'texture': 'ground_tex', 'texrepeat': '40 40', 'reflectance': '0.05'})
    ET.SubElement(asset, 'material', {'name': 'crop_mat', 'rgba': '0.22 0.54 0.20 0.88'})
    ET.SubElement(asset, 'material', {'name': 'bund_mat', 'rgba': '0.52 0.41 0.28 1.0'})
    ET.SubElement(asset, 'material', {'name': 'uav_body', 'rgba': spec['body_rgba']})
    ET.SubElement(asset, 'material', {'name': 'uav_accent', 'rgba': spec['accent_rgba']})
    ET.SubElement(asset, 'material', {'name': 'rotor_disk', 'rgba': '0.10 0.12 0.15 0.28'})
    ET.SubElement(asset, 'material', {'name': 'hopper_mat', 'rgba': '0.92 0.94 0.96 0.92' if mode == 'spread' else '0.18 0.62 0.88 0.85'})

    wb = ET.SubElement(root, 'worldbody')
    ET.SubElement(wb, 'light', {'pos': f'{cx:.1f} {cy:.1f} 120', 'dir': '0 0 -1', 'directional': 'true', 'diffuse': '0.8 0.8 0.75'})

    ET.SubElement(wb, 'geom', {
        'name': 'ground_plane', 'type': 'plane', 'pos': f'{cx:.2f} {cy:.2f} 0',
        'size': f'{half_x:.1f} {half_y:.1f} 0.1', 'material': 'ground_mat',
        'contype': '1', 'conaffinity': '1', 'friction': '0.9 0.01 0.001',
    })

    if crop_strips:
        h_crop = max(0.04, float(canopy_height_m) if canopy_height_m > 0 else 0.06)
        for idx, (sx0, sx1, sy0, sy1) in enumerate(crop_strips):
            ET.SubElement(wb, 'geom', {
                'name': f'crop_strip_{idx}', 'type': 'box',
                'pos': _fmt([0.5 * (sx0 + sx1), 0.5 * (sy0 + sy1), 0.5 * h_crop]),
                'size': _fmt([0.5 * (sx1 - sx0), 0.5 * (sy1 - sy0), 0.5 * h_crop]),
                'material': 'crop_mat', 'contype': '0', 'conaffinity': '0',
            })

    if bund_boxes:
        for idx, (bx, by, hx, hy, bh) in enumerate(bund_boxes):
            ET.SubElement(wb, 'geom', {
                'name': f'bund_{idx}', 'type': 'box',
                'pos': _fmt([bx, by, 0.5 * bh]),
                'size': _fmt([max(0.05, hx), max(0.05, hy), max(0.05, 0.5 * bh)]),
                'material': 'bund_mat', 'contype': '1', 'conaffinity': '1',
            })

    span = max(xmax - xmin, ymax - ymin, 60.0)
    ET.SubElement(wb, 'camera', {
        'name': 'cam_overview',
        'pos': _fmt([cx - 0.8 * span, cy - 0.8 * span, 0.65 * span]),
        'mode': 'targetbody', 'target': 'uav_chassis', 'fovy': '50',
    })
    ET.SubElement(wb, 'camera', {
        'name': 'cam_topdown',
        'pos': _fmt([cx, cy, max(45.0, 1.15 * span)]),
        'xyaxes': '1 0 0 0 1 0', 'fovy': '55',
    })

    uav = ET.SubElement(wb, 'body', {'name': 'uav_chassis', 'pos': _fmt(spawn_xyz)})
    ET.SubElement(uav, 'freejoint', {'name': 'uav_freejoint'})
    ET.SubElement(uav, 'inertial', {
        'pos': '0 0 0', 'mass': f'{m_empty:.4f}',
        'diaginertia': _fmt([ix, iy, iz]),
    })
    ET.SubElement(uav, 'site', {'name': 'uav_center', 'pos': '0 0 0', 'size': '0.06', 'rgba': '1 0.2 0.2 0.6'})
    ET.SubElement(uav, 'camera', {'name': 'cam_chase', 'pos': '-6.5 -4.0 3.2', 'mode': 'targetbody', 'target': 'uav_chassis', 'fovy': '55'})

    ET.SubElement(uav, 'geom', {'name': 'fuselage', 'type': 'box', 'size': '0.42 0.34 0.16', 'material': 'uav_body', 'contype': '1', 'conaffinity': '1'})
    ET.SubElement(uav, 'geom', {'name': 'canopy_top', 'type': 'box', 'pos': '0 0 0.16', 'size': '0.32 0.26 0.06', 'material': 'uav_accent', 'contype': '0', 'conaffinity': '0'})
    for side, sy in (('L', -0.45), ('R', 0.45)):
        ET.SubElement(uav, 'geom', {
            'name': f'skid_{side}', 'type': 'capsule',
            'fromto': _fmt([-0.55, sy, -0.58, 0.55, sy, -0.58]), 'size': '0.025',
            'material': 'uav_body', 'contype': '1', 'conaffinity': '1',
        })
        for sx in (-0.32, 0.32):
            ET.SubElement(uav, 'geom', {
                'name': f'strut_{side}_{sx:+.2f}', 'type': 'capsule',
                'fromto': _fmt([sx, sy * 0.72, -0.14, sx, sy, -0.58]), 'size': '0.02',
                'material': 'uav_body', 'contype': '0', 'conaffinity': '0',
            })

    for i, ang_deg in enumerate((45.0, 135.0, 225.0, 315.0)):
        rad = math.radians(ang_deg)
        ax, ay = arm * math.cos(rad), arm * math.sin(rad)
        ET.SubElement(uav, 'geom', {
            'name': f'arm_{i}', 'type': 'capsule',
            'fromto': _fmt([0.0, 0.0, 0.06, ax, ay, 0.12]), 'size': '0.032',
            'material': 'uav_body', 'contype': '0', 'conaffinity': '0',
        })
        ET.SubElement(uav, 'geom', {
            'name': f'rotor_upper_{i}', 'type': 'cylinder',
            'pos': _fmt([ax, ay, 0.22]), 'size': f'{r_rot:.3f} 0.012',
            'material': 'rotor_disk', 'contype': '0', 'conaffinity': '0',
        })
        ET.SubElement(uav, 'geom', {
            'name': f'rotor_lower_{i}', 'type': 'cylinder',
            'pos': _fmt([ax, ay, 0.04]), 'size': f'{r_rot:.3f} 0.012',
            'material': 'rotor_disk', 'contype': '0', 'conaffinity': '0',
        })
        ET.SubElement(uav, 'site', {'name': f'rotor_site_{i}', 'pos': _fmt([ax, ay, 0.13]), 'size': '0.04'})

    pay_body = ET.SubElement(uav, 'body', {'name': 'payload_mass_body', 'pos': '0 0 -0.18'})
    i_lat = max(0.05, m_pay * (3 * 0.26**2 + 0.45**2) / 12.0)
    i_ax = max(0.05, 0.5 * m_pay * 0.26**2)
    ET.SubElement(pay_body, 'inertial', {
        'pos': '0 0 0', 'mass': f'{m_pay:.4f}',
        'diaginertia': _fmt([i_lat, i_lat, i_ax]),
    })
    ET.SubElement(pay_body, 'geom', {
        'name': 'payload_vessel', 'type': 'cylinder',
        'pos': '0 0 0', 'size': '0.26 0.22',
        'material': 'hopper_mat', 'contype': '0', 'conaffinity': '0',
    })

    if mode == 'spread':
        sp_cfg = spec['spreader']
        z_disc = float(sp_cfg['disc_z_offset_m'])
        r_disc = float(sp_cfg['disc_radius_m'])
        disc_body = ET.SubElement(uav, 'body', {'name': 'spreader_disc', 'pos': _fmt([0.0, 0.0, z_disc])})
        ET.SubElement(disc_body, 'joint', {'name': 'disc_spin_joint', 'type': 'hinge', 'axis': '0 0 1', 'damping': '0.02'})
        ET.SubElement(disc_body, 'inertial', {'pos': '0 0 0', 'mass': '0.8', 'diaginertia': '0.016 0.016 0.032'})
        ET.SubElement(disc_body, 'geom', {'name': 'disc_plate', 'type': 'cylinder', 'size': f'{r_disc:.3f} 0.012', 'material': 'uav_accent', 'contype': '0', 'conaffinity': '0'})
        ET.SubElement(disc_body, 'site', {'name': 'emitter_center', 'pos': '0 0 -0.015', 'size': '0.04', 'rgba': '1 0.8 0.1 1'})
    else:
        sp_cfg = spec['sprayer']
        for idx, npos in enumerate(sp_cfg['nozzle_positions_body']):
            ET.SubElement(uav, 'geom', {
                'name': f'nozzle_geom_{idx}', 'type': 'cylinder',
                'pos': _fmt(npos), 'size': '0.05 0.03',
                'material': 'uav_accent', 'contype': '0', 'conaffinity': '0',
            })
            ET.SubElement(uav, 'site', {'name': f'nozzle_{idx}', 'pos': _fmt(npos), 'size': '0.03', 'rgba': '0.1 0.8 1.0 1'})
        ET.SubElement(uav, 'site', {'name': 'emitter_center', 'pos': _fmt([0.0, 0.0, sp_cfg['nozzle_z_offset_m']]), 'size': '0.04'})

    act = ET.SubElement(root, 'actuator')
    ET.SubElement(act, 'general', {'name': 'act_fz', 'site': 'uav_center', 'gear': '0 0 1 0 0 0', 'ctrlrange': '0 4500'})
    ET.SubElement(act, 'general', {'name': 'act_tx', 'site': 'uav_center', 'gear': '0 0 0 1 0 0', 'ctrlrange': '-800 800'})
    ET.SubElement(act, 'general', {'name': 'act_ty', 'site': 'uav_center', 'gear': '0 0 0 0 1 0', 'ctrlrange': '-800 800'})
    ET.SubElement(act, 'general', {'name': 'act_tz', 'site': 'uav_center', 'gear': '0 0 0 0 0 1', 'ctrlrange': '-400 400'})
    if mode == 'spread':
        ET.SubElement(act, 'velocity', {'name': 'act_disc_omega', 'joint': 'disc_spin_joint', 'kv': '1.0', 'ctrlrange': '0 200'})

    xml_str = ET.tostring(root, encoding='unicode')
    if out_xml_path is not None:
        p = Path(out_xml_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(xml_str, encoding='utf-8')
    return xml_str


def update_payload_mass_in_mj(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    payload_body_id: int,
    remain_kg: float,
) -> float:
    """Dynamically update MuJoCo payload body mass & inertia while preserving exact live state."""
    m = max(0.05, float(remain_kg))
    if abs(float(model.body_mass[payload_body_id]) - m) < 1e-4:
        return m
    qpos_bak = data.qpos.copy()
    qvel_bak = data.qvel.copy()
    ctrl_bak = data.ctrl.copy()
    t_bak = float(data.time)
    model.body_mass[payload_body_id] = m
    fill_h = max(0.05, 0.45 * min(1.0, m / 60.0))
    i_lat = max(0.02, m * (3.0 * 0.26**2 + fill_h**2) / 12.0)
    i_ax = max(0.02, 0.5 * m * 0.26**2)
    model.body_inertia[payload_body_id] = np.array([i_lat, i_lat, i_ax], dtype=np.float64)
    mujoco.mj_setConst(model, data)
    data.qpos[:] = qpos_bak
    data.qvel[:] = qvel_bak
    data.ctrl[:] = ctrl_bak
    data.time = t_bak
    mujoco.mj_forward(model, data)
    return m
