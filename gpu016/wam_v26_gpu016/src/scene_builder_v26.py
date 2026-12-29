#!/usr/bin/env python3
"""
Blender 4.3/4.5 Scene Builder for A0048_S0035 v2.6 (`A0048_S0035_v26_Forward.blend`).

Strictly aligned with `zhushan_env v2.6 / elev_v24_20261226`:
  - Terrain mesh (`ZhushanTerrain_v26`) built on 3 m grid (`148 x 261`) with `z_gnd_v26_3m`
    (Pad A anchored at 112.17 m, Pad B corrected from legacy 102.11 m to ~119.2 m!).
  - Real Cop30 outer mountain skirt (`DistantMountainSkirt_v26`) covering [-1800, 2200] x [-1800, 1800] m
    so even out-of-box flights entering the north valley (y = 220..350 m) fly over real topography!
  - Batched `MetaCHMForest_v26` (~6,000+ Sichuan Mao-bamboo clumps, broadleafs, firs, shrubs):
      * Radar-covered zones (`radar_weight_3m >= 0.2`): crown tops track `z_grid + radar_offset_3m`!
      * Uncovered zones (`radar_weight_3m < 0.2`): full Meta 1 m `chm_grid_1m`!
      * Cleared at Pad A, Pad B, historical yards, and real satellite-segmented roads!
      * Merged into ~8 world-space static meshes for ultra-fast EEVEE Next GPU & Cycles rendering!
  - Real roads from `A0048_S0035_ai_pad_road_hist.json`, Pad A tarp/bamboo pile/truck, Pad B clearing.
  - Dynamic objects: `SlungBambooBundle`, `SlingCable`, `AirframeCornerArms`.
  - Single horizon-stabilized forward camera `ForwardFPV` (14.5 mm / 36 mm, -25.0 deg, no HUD).
  - Packs all textures (`bpy.ops.file.pack_all()`) so the `.blend` is 100% self-contained.

Usage (inside Blender 4.3/4.5):
  blender -b --factory-startup -P scene_builder_v26.py -- \
    --scene-dir /workspace/assets/A0048_S0035 \
    --terrain-npz /workspace/assets/terrain_v26_grids.npz \
    --roads-json /workspace/assets/A0048_S0035_ai_pad_road_hist.json \
    --out-blend /workspace/assets/A0048_S0035_v26_Forward.blend
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import bmesh
import bpy
import mathutils
import numpy as np

# Ensure sibling imports work under Blender
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from camera_pose_v26 import (
    DEFAULT_LENS_MM,
    DEFAULT_PITCH_DEG,
    DEFAULT_SENSOR_WIDTH_MM,
    compute_camera_pose,
)
from terrain_v26 import TerrainV26, bilinear_sample


WEATHER_PRESETS = {
    "sichuan_clear": {
        "sky_mode": "nishita",
        "sun_elevation_deg": 38.0,
        "sun_rotation_deg": 118.0,
        "air_density": 1.35,
        "dust_density": 1.35,
        "ozone_density": 1.35,
        "world_strength": 0.34,
        "eevee_sun_energy": 10.5,
        "eevee_bg_strength": 0.58,
        "eevee_exposure": -1.10,
        "mist_start": 110.0,
        "mist_depth": 1150.0,
        "mist_color": (0.34, 0.46, 0.60),
        "mist_max": 0.52,
        "exposure": -1.35,
    },
    "sichuan_mist": {
        "sky_mode": "overcast",
        "sky_color_low": (0.50, 0.57, 0.66),
        "sky_color_high": (0.34, 0.42, 0.52),
        "sun_elevation_deg": 42.0,
        "sun_rotation_deg": 95.0,
        "sun_energy": 1.15,
        "sun_angle_deg": 18.0,
        "world_strength": 1.05,
        "eevee_sun_energy": 3.2,
        "eevee_bg_strength": 0.95,
        "eevee_exposure": -0.55,
        "mist_start": 55.0,
        "mist_depth": 500.0,
        "mist_color": (0.42, 0.51, 0.60),
        "mist_max": 0.68,
        "exposure": -0.55,
    },
    "morning_sun": {
        "sky_mode": "nishita",
        "sun_elevation_deg": 24.0,
        "sun_rotation_deg": 78.0,
        "air_density": 1.65,
        "dust_density": 2.00,
        "ozone_density": 1.45,
        "world_strength": 0.32,
        "eevee_sun_energy": 9.5,
        "eevee_bg_strength": 0.52,
        "eevee_exposure": -1.05,
        "mist_start": 80.0,
        "mist_depth": 850.0,
        "mist_color": (0.46, 0.50, 0.58),
        "mist_max": 0.50,
        "exposure": -1.25,
    },
    "overcast_diffuse": {
        "sky_mode": "overcast",
        "sky_color_low": (0.56, 0.62, 0.68),
        "sky_color_high": (0.42, 0.49, 0.56),
        "sun_elevation_deg": 55.0,
        "sun_rotation_deg": 140.0,
        "sun_energy": 0.72,
        "sun_angle_deg": 35.0,
        "world_strength": 1.18,
        "eevee_sun_energy": 2.2,
        "eevee_bg_strength": 1.05,
        "eevee_exposure": -0.50,
        "mist_start": 120.0,
        "mist_depth": 1200.0,
        "mist_color": (0.46, 0.53, 0.62),
        "mist_max": 0.40,
        "exposure": -0.50,
    },
}


def set_input_safe(node, name: str, val):
    if node is not None and name in node.inputs:
        node.inputs[name].default_value = val


def make_pbr_mat(name: str, color, roughness=0.76, subsurface=0.0, metallic=0.0, spec=0.14):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    set_input_safe(bsdf, "Base Color", (*color, 1.0))
    set_input_safe(bsdf, "Roughness", roughness)
    set_input_safe(bsdf, "Metallic", metallic)
    set_input_safe(bsdf, "Specular IOR Level", spec)
    if subsurface > 0.0:
        set_input_safe(bsdf, "Subsurface Weight", subsurface)
        set_input_safe(bsdf, "Subsurface Scale", 0.06)
    return mat


def make_foliage_mat(name: str, base_rgb, dark_rgb, roughness=0.72, subsurface=0.14, spec=0.10):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    set_input_safe(bsdf, "Roughness", roughness)
    set_input_safe(bsdf, "Specular IOR Level", spec)
    set_input_safe(bsdf, "Subsurface Weight", subsurface)
    set_input_safe(bsdf, "Subsurface Scale", 0.05)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 0.18
    noise.inputs["Detail"].default_value = 4.0
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = (*dark_rgb, 1.0)
    mix.inputs["B"].default_value = (*base_rgb, 1.0)
    nt.links.new(noise.outputs["Fac"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    return mat


def _build_detailed_terrain_material(tex_path: Path):
    mat = bpy.data.materials.new("TerrainPBR_v26")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    set_input_safe(bsdf, "Roughness", 0.92)
    set_input_safe(bsdf, "Specular IOR Level", 0.08)

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    noise_macro = nt.nodes.new("ShaderNodeTexNoise")
    noise_macro.inputs["Scale"].default_value = 0.22
    noise_macro.inputs["Detail"].default_value = 7.0
    noise_macro.inputs["Roughness"].default_value = 0.68
    nt.links.new(tex_coord.outputs["Object"], noise_macro.inputs["Vector"])

    noise_micro = nt.nodes.new("ShaderNodeTexNoise")
    noise_micro.inputs["Scale"].default_value = 2.6
    noise_micro.inputs["Detail"].default_value = 9.0
    noise_micro.inputs["Roughness"].default_value = 0.72
    nt.links.new(tex_coord.outputs["Object"], noise_micro.inputs["Vector"])

    ramp_litter = nt.nodes.new("ShaderNodeValToRGB")
    ramp_litter.color_ramp.elements[0].position = 0.25
    ramp_litter.color_ramp.elements[0].color = (0.042, 0.068, 0.022, 1.0)
    e_mid = ramp_litter.color_ramp.elements.new(0.55)
    e_mid.color = (0.088, 0.112, 0.036, 1.0)
    ramp_litter.color_ramp.elements[-1].position = 0.85
    ramp_litter.color_ramp.elements[-1].color = (0.145, 0.125, 0.068, 1.0)
    nt.links.new(noise_micro.outputs["Fac"], ramp_litter.inputs["Fac"])

    if tex_path.exists():
        tex_img = nt.nodes.new("ShaderNodeTexImage")
        img = bpy.data.images.load(str(tex_path))
        img.pack()
        tex_img.image = img
        tex_img.extension = "EXTEND"
        nt.links.new(tex_coord.outputs["UV"], tex_img.inputs["Vector"])

        hsv = nt.nodes.new("ShaderNodeHueSaturation")
        hsv.inputs["Saturation"].default_value = 0.88
        hsv.inputs["Value"].default_value = 0.80
        nt.links.new(tex_img.outputs["Color"], hsv.inputs["Color"])

        mix_detail = nt.nodes.new("ShaderNodeMix")
        mix_detail.data_type = "RGBA"
        mix_detail.blend_type = "MIX"
        mix_detail.inputs["Factor"].default_value = 0.28
        nt.links.new(hsv.outputs["Color"], mix_detail.inputs["A"])
        nt.links.new(ramp_litter.outputs["Color"], mix_detail.inputs["B"])

        mix_ov = nt.nodes.new("ShaderNodeMix")
        mix_ov.data_type = "RGBA"
        mix_ov.blend_type = "OVERLAY"
        mix_ov.inputs["Factor"].default_value = 0.26
        nt.links.new(mix_detail.outputs["Result"], mix_ov.inputs["A"])
        nt.links.new(noise_macro.outputs["Fac"], mix_ov.inputs["B"])
        nt.links.new(mix_ov.outputs["Result"], bsdf.inputs["Base Color"])
    else:
        nt.links.new(ramp_litter.outputs["Color"], bsdf.inputs["Base Color"])

    bump_macro = nt.nodes.new("ShaderNodeBump")
    bump_macro.inputs["Strength"].default_value = 0.30
    bump_macro.inputs["Distance"].default_value = 0.8
    nt.links.new(noise_macro.outputs["Fac"], bump_macro.inputs["Height"])

    bump_micro = nt.nodes.new("ShaderNodeBump")
    bump_micro.inputs["Strength"].default_value = 0.40
    bump_micro.inputs["Distance"].default_value = 0.22
    nt.links.new(noise_micro.outputs["Fac"], bump_micro.inputs["Height"])
    nt.links.new(bump_macro.outputs["Normal"], bump_micro.inputs["Normal"])
    nt.links.new(bump_micro.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def build_terrain_mesh_v26(scene_dir: Path, terr: TerrainV26, terrain_mode: str = "v26_empirical"):
    """Build 3 m hero terrain mesh using v2.6 empirical ground elevation (or legacy FABDEM)."""
    z_src = terr.z_gnd_v26_3m if terrain_mode == "v26_empirical" else terr.z_fab_3m
    ny, nx = z_src.shape
    xs = np.linspace(terr.x_min, terr.x_max, nx)
    ys = np.linspace(terr.y_min, terr.y_max, ny)

    bm = bmesh.new()
    verts = [[None] * nx for _ in range(ny)]
    for r in range(ny):
        y = float(ys[r])
        for c in range(nx):
            verts[r][c] = bm.verts.new((float(xs[c]), y, float(z_src[r, c])))
    bm.verts.ensure_lookup_table()

    uv_layer = bm.loops.layers.uv.new("UVMap")
    for r in range(ny - 1):
        v0 = r / float(ny - 1)
        v1 = (r + 1) / float(ny - 1)
        for c in range(nx - 1):
            u0 = c / float(nx - 1)
            u1 = (c + 1) / float(nx - 1)
            f = bm.faces.new((verts[r][c], verts[r][c + 1], verts[r + 1][c + 1], verts[r + 1][c]))
            f.smooth = True
            for loop, uv in zip(f.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
                loop[uv_layer].uv = uv

    mesh = bpy.data.meshes.new("ZhushanTerrainV26Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("ZhushanTerrain_v26", mesh)
    bpy.context.collection.objects.link(obj)

    tex_path = scene_dir / "texture_esri_z17.png"
    if not tex_path.exists():
        tex_path = scene_dir / "texture.png"
    obj.data.materials.append(_build_detailed_terrain_material(tex_path))
    return obj


def _fbm_ridge(x: float, y: float) -> float:
    h = 0.0
    h += 60.0 * (0.5 + 0.5 * math.sin(0.0018 * x + 0.0014 * y + 0.7)) * math.cos(0.0013 * x - 0.0020 * y)
    h += 32.0 * math.sin(0.0036 * x - 0.0024 * y + 1.4) * math.cos(0.0029 * y + 0.4)
    h += 14.0 * math.sin(0.0068 * x + 0.0055 * y + 2.1)
    return h


def build_distant_mountain_skirt_v26(terr: TerrainV26):
    """Concentric outer terrain backed by real Cop30 DEM (within [-1800, 2200] x [-1800, 1800] m)."""
    cx = 0.5 * (terr.x_min + terr.x_max)
    cy = 0.5 * (terr.y_min + terr.y_max)
    hx = 0.5 * (terr.x_max - terr.x_min)
    hy = 0.5 * (terr.y_max - terr.y_min)
    z_med = float(np.median(terr.z_gnd_v26_3m))

    n_ang = 240
    radii = [
        0.996, 1.004, 1.04, 1.10, 1.20, 1.35, 1.55, 1.80,
        2.15, 2.60, 3.20, 4.00, 5.00, 6.20, 7.60, 9.20,
    ]
    bm = bmesh.new()
    rings = []
    # Smoothly compute real Cop30 outer terrain with continuous distance blend (ZERO step cliffs/wedges!)
    for ri, r_scale in enumerate(radii):
        ring = []
        pts_x = []
        pts_y = []
        edge_x = []
        edge_y = []
        for ai in range(n_ang):
            ang = 2.0 * math.pi * ai / n_ang
            ca, sa = math.cos(ang), math.sin(ang)
            m = max(abs(ca) / hx, abs(sa) / hy, 1e-6)
            bx = cx + ca / m
            by = cy + sa / m
            # Smoothly transition from box boundary to circular rings so outer mountain walls have zero corner creases!
            r_circ = math.hypot(hx, hy) * r_scale
            circ_t = min(1.0, max(0.0, (r_scale - 1.05) / 1.2))
            circ_s = circ_t * circ_t * (3.0 - 2.0 * circ_t)
            px_box = cx + (bx - cx) * r_scale
            py_box = cy + (by - cy) * r_scale
            px = (1.0 - circ_s) * px_box + circ_s * (cx + ca * r_circ)
            py = (1.0 - circ_s) * py_box + circ_s * (cy + sa * r_circ)
            pts_x.append(px); pts_y.append(py)
            edge_x.append(bx); edge_y.append(by)

        px_a = np.asarray(pts_x, dtype=np.float64)
        py_a = np.asarray(pts_y, dtype=np.float64)
        z_real = terr.sample_ground_v26(px_a, py_a)
        z_edge = terr.sample_ground_v26(np.asarray(edge_x), np.asarray(edge_y))

        for ai in range(n_ang):
            px, py = pts_x[ai], pts_y[ai]
            if ri == 0:
                pz = float(z_edge[ai]) - 0.35
            elif ri == 1:
                pz = float(z_edge[ai]) - 0.08
            else:
                # Continuous smooth distance to Cop30 tile safe interior boundary
                if terr.has_outer:
                    d_out_x = max(0.0, (terr.ox_min + 260.0) - px, px - (terr.ox_max - 260.0))
                    d_out_y = max(0.0, (terr.oy_min + 260.0) - py, py - (terr.oy_max - 260.0))
                    d_over = math.hypot(d_out_x, d_out_y)
                    far_t = min(1.0, d_over / 500.0)
                else:
                    far_t = min(1.0, max(0.0, (r_scale - 1.15) / 2.5))
                far_s = far_t * far_t * (3.0 - 2.0 * far_t)
                z_far = z_med + 10.0 * max(0.0, r_scale - 3.2) ** 1.05 + _fbm_ridge(px, py)
                pz = (1.0 - far_s) * float(z_real[ai]) + far_s * z_far
            ring.append(bm.verts.new((px, py, pz)))
        rings.append(ring)

    for ri in range(len(rings) - 1):
        for ai in range(n_ang):
            ai2 = (ai + 1) % n_ang
            f = bm.faces.new((rings[ri][ai], rings[ri][ai2], rings[ri + 1][ai2], rings[ri + 1][ai]))
            f.smooth = True

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    mesh = bpy.data.meshes.new("DistantMountainSkirtV26Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("DistantMountainSkirt_v26", mesh)
    bpy.context.collection.objects.link(obj)

    mat = bpy.data.materials.new("DistantForestMat_v26")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    set_input_safe(bsdf, "Roughness", 0.94)
    set_input_safe(bsdf, "Specular IOR Level", 0.04)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    n1 = nt.nodes.new("ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 0.032
    n1.inputs["Detail"].default_value = 10.0
    n1.inputs["Roughness"].default_value = 0.72
    nt.links.new(tc.outputs["Object"], n1.inputs["Vector"])

    n2 = nt.nodes.new("ShaderNodeTexNoise")
    n2.inputs["Scale"].default_value = 0.0085
    n2.inputs["Detail"].default_value = 6.0
    n2.inputs["Roughness"].default_value = 0.62
    nt.links.new(tc.outputs["Object"], n2.inputs["Vector"])

    mix_fac = nt.nodes.new("ShaderNodeMix")
    mix_fac.data_type = "FLOAT"
    mix_fac.inputs["Factor"].default_value = 0.42
    nt.links.new(n1.outputs["Fac"], mix_fac.inputs["A"])
    nt.links.new(n2.outputs["Fac"], mix_fac.inputs["B"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.24
    ramp.color_ramp.elements[0].color = (0.014, 0.044, 0.018, 1.0)
    el_mid = ramp.color_ramp.elements.new(0.52)
    el_mid.color = (0.028, 0.072, 0.024, 1.0)
    ramp.color_ramp.elements[-1].position = 0.80
    ramp.color_ramp.elements[-1].color = (0.052, 0.112, 0.034, 1.0)
    nt.links.new(mix_fac.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.65
    bump.inputs["Distance"].default_value = 2.4
    nt.links.new(n1.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    obj.data.materials.append(mat)
    return obj


def _add_leaf_spray(bm, origin: mathutils.Vector, base_ang: float, rng: random.Random,
                    n_blades: int, len_range, wid_mult_range, droop_range, mat_choices):
    for sp in range(n_blades):
        s_ang = base_ang + rng.uniform(-2.7, 2.7) + sp * (2.0 * math.pi / max(n_blades, 1))
        s_len = rng.uniform(*len_range)
        s_wid = s_len * rng.uniform(*wid_mult_range)
        dx, dy = math.cos(s_ang), math.sin(s_ang)
        px_n, py_n = -dy, dx
        droop = rng.uniform(*droop_range)
        twig = origin + mathutils.Vector((dx * rng.uniform(0.01, 0.045), dy * rng.uniform(0.01, 0.045), rng.uniform(-0.01, 0.025)))
        v0 = bm.verts.new(twig)
        v1 = bm.verts.new(twig + mathutils.Vector((dx * s_len * 0.42 + px_n * s_wid * 0.5, dy * s_len * 0.42 + py_n * s_wid * 0.5, droop * 0.22 + 0.012)))
        v2 = bm.verts.new(twig + mathutils.Vector((dx * s_len, dy * s_len, droop)))
        v3 = bm.verts.new(twig + mathutils.Vector((dx * s_len * 0.42 - px_n * s_wid * 0.5, dy * s_len * 0.42 - py_n * s_wid * 0.5, droop * 0.22 + 0.012)))
        f = bm.faces.new((v0, v1, v2, v3))
        f.material_index = rng.choice(mat_choices)
        f.smooth = True


def _add_pole_cylinder(bm, p0, p1, r0, r1, sides=7, mat_idx=0):
    d = p1 - p0
    if d.length < 1e-4:
        return
    dn = d.normalized()
    ref = mathutils.Vector((0.0, 0.0, 1.0)) if abs(dn.z) < 0.9 else mathutils.Vector((1.0, 0.0, 0.0))
    u = dn.cross(ref).normalized()
    v = dn.cross(u).normalized()
    ring0 = [bm.verts.new(p0 + r0 * (math.cos(2 * math.pi * k / sides) * u + math.sin(2 * math.pi * k / sides) * v)) for k in range(sides)]
    ring1 = [bm.verts.new(p1 + r1 * (math.cos(2 * math.pi * k / sides) * u + math.sin(2 * math.pi * k / sides) * v)) for k in range(sides)]
    for k in range(sides):
        k2 = (k + 1) % sides
        f = bm.faces.new((ring0[k], ring0[k2], ring1[k2], ring1[k]))
        f.material_index = mat_idx
        f.smooth = True


def create_bamboo_clump_mesh(variant_idx: int, mat_culm, mat_leaf_a, mat_leaf_b):
    rng = random.Random(1000 + variant_idx * 97)
    bm = bmesh.new()
    n_culms = 7
    for c in range(n_culms):
        ang = (2.0 * math.pi * c / n_culms) + rng.uniform(-0.35, 0.35)
        base_r = rng.uniform(0.025, 0.13)
        bx, by = base_r * math.cos(ang), base_r * math.sin(ang)
        h_culm = rng.uniform(0.84, 1.02)
        bend = rng.uniform(0.14, 0.30)
        n_seg = 6
        pts = [mathutils.Vector((bx + bend * ((s / n_seg) ** 2.05) * math.cos(ang),
                                 by + bend * ((s / n_seg) ** 2.05) * math.sin(ang),
                                 (s / n_seg) * h_culm)) for s in range(n_seg + 1)]
        sides = 5
        rings = []
        for s, p in enumerate(pts):
            t = s / float(n_seg)
            rad = 0.0115 * (1.0 - 0.65 * t)
            rings.append([bm.verts.new((p.x + rad * math.cos(2.0 * math.pi * k / sides),
                                        p.y + rad * math.sin(2.0 * math.pi * k / sides), p.z))
                          for k in range(sides)])
        for s in range(n_seg):
            for k in range(sides):
                k2 = (k + 1) % sides
                f = bm.faces.new((rings[s][k], rings[s][k2], rings[s + 1][k2], rings[s + 1][k]))
                f.material_index = 0
                f.smooth = True
        for leaf_t in (0.45, 0.56, 0.66, 0.75, 0.84, 0.92, 0.99):
            idx = min(n_seg - 1, int(leaf_t * n_seg))
            frac = leaf_t * n_seg - idx
            origin = pts[idx].lerp(pts[idx + 1], frac)
            _add_leaf_spray(bm, origin, ang, rng, n_blades=(5 if leaf_t > 0.60 else 3),
                            len_range=(0.075, 0.145), wid_mult_range=(0.20, 0.30),
                            droop_range=(-0.055, 0.018), mat_choices=(1, 1, 2))
    mesh = bpy.data.meshes.new(f"BambooClumpVar{variant_idx}")
    bm.to_mesh(mesh); bm.free()
    mesh.materials.append(mat_culm); mesh.materials.append(mat_leaf_a); mesh.materials.append(mat_leaf_b)
    return mesh


def create_realistic_broadleaf_mesh(variant_idx: int, mat_bark, mat_leaf_a, mat_leaf_b):
    rng = random.Random(3000 + variant_idx * 71)
    bm = bmesh.new()
    trunk_pts = [
        mathutils.Vector((0.0, 0.0, 0.0)),
        mathutils.Vector((rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), 0.25)),
        mathutils.Vector((rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), 0.50)),
        mathutils.Vector((rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), 0.72)),
    ]
    sides = 5
    rings = []
    for s, p in enumerate(trunk_pts):
        rad = 0.038 * (1.0 - 0.58 * (s / 3.0))
        rings.append([bm.verts.new((p.x + rad * math.cos(2 * math.pi * k / sides),
                                    p.y + rad * math.sin(2 * math.pi * k / sides), p.z)) for k in range(sides)])
    for s in range(len(trunk_pts) - 1):
        for k in range(sides):
            k2 = (k + 1) % sides
            f = bm.faces.new((rings[s][k], rings[s][k2], rings[s + 1][k2], rings[s + 1][k]))
            f.material_index = 0; f.smooth = True

    for b in range(10):
        t_h = rng.uniform(0.38, 0.78)
        ang = 2.0 * math.pi * b / 10.0 + rng.uniform(-0.35, 0.35)
        reach = rng.uniform(0.18, 0.34) * (1.18 - 0.45 * t_h)
        rise = rng.uniform(0.10, 0.24)
        p0 = mathutils.Vector((0.0, 0.0, t_h))
        p1 = mathutils.Vector((reach * math.cos(ang), reach * math.sin(ang), min(0.98, t_h + rise)))
        d = (p1 - p0).normalized()
        side = d.cross(mathutils.Vector((0.0, 0.0, 1.0)))
        side = mathutils.Vector((1.0, 0.0, 0.0)) if side.length < 1e-4 else side.normalized()
        v0 = bm.verts.new(p0 + side * 0.012); v1 = bm.verts.new(p0 - side * 0.012)
        v2 = bm.verts.new(p1 - side * 0.004); v3 = bm.verts.new(p1 + side * 0.004)
        fb = bm.faces.new((v0, v1, v2, v3)); fb.material_index = 0
        for frac in (0.50, 0.76, 1.0):
            _add_leaf_spray(bm, p0.lerp(p1, frac), ang, rng, n_blades=8,
                            len_range=(0.10, 0.18), wid_mult_range=(0.45, 0.65),
                            droop_range=(-0.05, 0.06), mat_choices=(1, 1, 2))
    mesh = bpy.data.meshes.new(f"BroadleafVar{variant_idx}")
    bm.to_mesh(mesh); bm.free()
    mesh.materials.append(mat_bark); mesh.materials.append(mat_leaf_a); mesh.materials.append(mat_leaf_b)
    return mesh


def create_mountain_fir_mesh(variant_idx: int, mat_bark, mat_needle_a, mat_needle_b):
    rng = random.Random(5000 + variant_idx * 43)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=5, radius1=0.028, radius2=0.005, depth=0.92,
                          matrix=mathutils.Matrix.Translation((0.0, 0.0, 0.46)))
    for f in bm.faces:
        f.material_index = 0; f.smooth = True
    n_tiers = 8
    for ti in range(n_tiers):
        h = 0.24 + 0.72 * (ti / float(n_tiers - 1))
        rad = 0.26 * (1.0 - 0.80 * (ti / float(n_tiers - 1)))
        n_fronds = 6 if ti < 5 else 4
        base_rot = ti * 0.65 + rng.uniform(-0.2, 0.2)
        for fi in range(n_fronds):
            ang = base_rot + 2.0 * math.pi * fi / n_fronds + rng.uniform(-0.22, 0.22)
            dx, dy = math.cos(ang), math.sin(ang)
            px, py = -dy, dx
            w = rad * 0.42
            droop = -0.055 * (1.0 - 0.55 * (ti / float(n_tiers - 1)))
            v0 = bm.verts.new((0.0, 0.0, h))
            v1 = bm.verts.new((dx * rad * 0.45 + px * w, dy * rad * 0.45 + py * w, h + droop * 0.4))
            v2 = bm.verts.new((dx * rad, dy * rad, h + droop))
            v3 = bm.verts.new((dx * rad * 0.45 - px * w, dy * rad * 0.45 - py * w, h + droop * 0.4))
            ff = bm.faces.new((v0, v1, v2, v3))
            ff.material_index = 1 if (ti + fi) % 2 == 0 else 2
            ff.smooth = True
    mesh = bpy.data.meshes.new(f"MountainFirVar{variant_idx}")
    bm.to_mesh(mesh); bm.free()
    mesh.materials.append(mat_bark); mesh.materials.append(mat_needle_a); mesh.materials.append(mat_needle_b)
    return mesh


def create_understory_shrub_mesh(variant_idx: int, mat_a, mat_b):
    rng = random.Random(7000 + variant_idx * 31)
    bm = bmesh.new()
    _add_leaf_spray(bm, mathutils.Vector((0.0, 0.0, 0.06)), 0.0, rng, n_blades=14,
                    len_range=(0.45, 0.95), wid_mult_range=(0.24, 0.36),
                    droop_range=(0.15, 0.52), mat_choices=(0, 1))
    mesh = bpy.data.meshes.new(f"ShrubVar{variant_idx}")
    bm.to_mesh(mesh); bm.free()
    mesh.materials.append(mat_a); mesh.materials.append(mat_b)
    return mesh


def _build_batched_mesh_from_instances(name: str, tmpl_mesh, instances: list):
    k = len(instances)
    n_v = len(tmpl_mesh.vertices)
    n_l = len(tmpl_mesh.loops)
    n_p = len(tmpl_mesh.polygons)

    verts = np.empty(n_v * 3, dtype=np.float32)
    tmpl_mesh.vertices.foreach_get("co", verts)
    verts = verts.reshape(n_v, 3)

    loop_verts = np.empty(n_l, dtype=np.int32)
    tmpl_mesh.loops.foreach_get("vertex_index", loop_verts)
    loop_starts = np.empty(n_p, dtype=np.int32)
    tmpl_mesh.polygons.foreach_get("loop_start", loop_starts)
    loop_totals = np.empty(n_p, dtype=np.int32)
    tmpl_mesh.polygons.foreach_get("loop_total", loop_totals)
    mat_idxs = np.empty(n_p, dtype=np.int32)
    tmpl_mesh.polygons.foreach_get("material_index", mat_idxs)
    smooths = np.empty(n_p, dtype=bool)
    tmpl_mesh.polygons.foreach_get("use_smooth", smooths)

    arr = np.asarray(instances, dtype=np.float32)
    t_xyz = arr[:, 0:3]
    rx, ry, rz = arr[:, 3], arr[:, 4], arr[:, 5]
    sx, sy, sz = arr[:, 6], arr[:, 7], arr[:, 8]
    cx, sxr = np.cos(rx), np.sin(rx)
    cy, syr = np.cos(ry), np.sin(ry)
    cz, szr = np.cos(rz), np.sin(rz)

    m = np.empty((k, 3, 3), dtype=np.float32)
    m[:, 0, 0] = (cz * cy) * sx
    m[:, 0, 1] = (cz * syr * sxr - szr * cx) * sy
    m[:, 0, 2] = (cz * syr * cx + szr * sxr) * sz
    m[:, 1, 0] = (szr * cy) * sx
    m[:, 1, 1] = (szr * syr * sxr + cz * cx) * sy
    m[:, 1, 2] = (szr * syr * cx - cz * sxr) * sz
    m[:, 2, 0] = (-syr) * sx
    m[:, 2, 1] = (cy * sxr) * sy
    m[:, 2, 2] = (cy * cx) * sz

    all_v = np.einsum("kij,vj->kvi", m, verts) + t_xyz[:, None, :]
    v_off = (np.arange(k, dtype=np.int32) * n_v)[:, None]
    l_off = (np.arange(k, dtype=np.int32) * n_l)[:, None]
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(k * n_v)
    mesh.vertices.foreach_set("co", all_v.ravel())
    mesh.loops.add(k * n_l)
    mesh.loops.foreach_set("vertex_index", (loop_verts[None, :] + v_off).ravel())
    mesh.polygons.add(k * n_p)
    mesh.polygons.foreach_set("loop_start", (loop_starts[None, :] + l_off).ravel())
    mesh.polygons.foreach_set("loop_total", np.tile(loop_totals, k))
    mesh.polygons.foreach_set("material_index", np.tile(mat_idxs, k))
    mesh.polygons.foreach_set("use_smooth", np.tile(smooths, k))
    mesh.update(calc_edges=True)
    for mat in tmpl_mesh.materials:
        mesh.materials.append(mat)
    return bpy.data.objects.new(name, mesh)


def _point_near_roads(px: float, py: float, road_segs: list, thresh_m: float = 3.2) -> bool:
    t2 = thresh_m * thresh_m
    for x0, y0, x1, y1 in road_segs:
        if px < min(x0, x1) - thresh_m or px > max(x0, x1) + thresh_m:
            continue
        if py < min(y0, y1) - thresh_m or py > max(y0, y1) + thresh_m:
            continue
        dx, dy = x1 - x0, y1 - y0
        l2 = dx * dx + dy * dy
        if l2 < 1e-6:
            d2 = (px - x0) ** 2 + (py - y0) ** 2
        else:
            u = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / l2))
            d2 = (px - (x0 + u * dx)) ** 2 + (py - (y0 + u * dy)) ** 2
        if d2 <= t2:
            return True
    return False


def populate_forest_v26(terr: TerrainV26, meta: dict, road_doc: dict | None, seed: int = 20261227, batch_forest: bool = True):
    """Scatter ~6,000+ trees aligned to v2.6 empirical surface (covered -> z_surf_emp, uncovered -> chm_1m)."""
    pad_a = meta["pad_A"]
    pad_b = meta["pad_B"]
    dist_ab = float(meta["distance_m"])

    # Collect in-box road segments & historical yards for realistic clearing
    road_segs = []
    clear_pts = [(float(pad_a[0]), float(pad_a[1]), 11.5), (float(pad_b[0]), float(pad_b[1]), 7.5)]
    if road_doc:
        for yd in road_doc.get("hist_yards", []):
            if yd.get("n", 0) >= 10:
                clear_pts.append((float(yd["x"]), float(yd["y"]), 10.0))
        for rd in road_doc.get("roads_local", []):
            pts = rd.get("points", [])
            for a, b in zip(pts[:-1], pts[1:]):
                if (terr.x_min - 20 <= a[0] <= terr.x_max + 20) and (terr.y_min - 20 <= a[1] <= terr.y_max + 20):
                    road_segs.append((float(a[0]), float(a[1]), float(b[0]), float(b[1])))

    mat_culm = make_pbr_mat("BambooCulm", (0.095, 0.145, 0.036), roughness=0.62, spec=0.14)
    mat_leaf_1 = make_foliage_mat("BambooLeafMid", (0.030, 0.105, 0.016), (0.016, 0.064, 0.010), roughness=0.72, subsurface=0.12)
    mat_leaf_2 = make_foliage_mat("BambooLeafDeep", (0.016, 0.068, 0.011), (0.009, 0.042, 0.007), roughness=0.76, subsurface=0.08)
    mat_leaf_3 = make_foliage_mat("BambooLeafSun", (0.060, 0.142, 0.022), (0.032, 0.092, 0.014), roughness=0.68, subsurface=0.14)
    mat_bark = make_pbr_mat("TreeBark", (0.095, 0.072, 0.050), roughness=0.92, spec=0.06)
    mat_broad_1 = make_foliage_mat("BroadleafDeep", (0.024, 0.088, 0.022), (0.014, 0.058, 0.014), roughness=0.78, subsurface=0.08)
    mat_broad_2 = make_foliage_mat("BroadleafOlive", (0.052, 0.125, 0.030), (0.030, 0.082, 0.020), roughness=0.76, subsurface=0.10)
    mat_fir_1 = make_foliage_mat("FirDeep", (0.018, 0.065, 0.020), (0.012, 0.044, 0.015), roughness=0.80, subsurface=0.06)
    mat_fir_2 = make_foliage_mat("FirMid", (0.034, 0.095, 0.026), (0.020, 0.062, 0.018), roughness=0.78, subsurface=0.08)
    mat_shrub_1 = make_foliage_mat("ShrubA", (0.058, 0.135, 0.028), (0.032, 0.085, 0.018), roughness=0.80, subsurface=0.12)
    mat_shrub_2 = make_foliage_mat("ShrubB", (0.095, 0.145, 0.035), (0.055, 0.095, 0.022), roughness=0.82, subsurface=0.10)

    bam_meshes = [
        create_bamboo_clump_mesh(0, mat_culm, mat_leaf_1, mat_leaf_2),
        create_bamboo_clump_mesh(1, mat_culm, mat_leaf_3, mat_leaf_1),
        create_bamboo_clump_mesh(2, mat_culm, mat_leaf_2, mat_leaf_3),
    ]
    broad_meshes = [
        create_realistic_broadleaf_mesh(0, mat_bark, mat_broad_1, mat_broad_2),
        create_realistic_broadleaf_mesh(1, mat_bark, mat_broad_2, mat_broad_1),
    ]
    fir_meshes = [create_mountain_fir_mesh(0, mat_bark, mat_fir_1, mat_fir_2)]
    shrub_meshes = [
        create_understory_shrub_mesh(0, mat_shrub_1, mat_shrub_2),
        create_understory_shrub_mesh(1, mat_shrub_2, mat_shrub_1),
    ]

    forest_col = bpy.data.collections.new("MetaCHMForest_v26")
    bpy.context.scene.collection.children.link(forest_col)

    rng = np.random.default_rng(seed)
    batched_buckets = {}
    count_tree = 0
    count_shrub = 0
    covered_top_errs = []

    ny1, nx1 = terr.chm_1m.shape
    zones = [
        (-70.0, dist_ab + 130.0, -90.0, 90.0, 3.6, 1.5),
        (-140.0, dist_ab + 200.0, -155.0, 175.0, 6.6, 2.6),
        (terr.x_min + 8.0, terr.x_max - 8.0, terr.y_min + 8.0, terr.y_max - 8.0, 12.0, 4.5),
        # Sparse outer north valley extension so OOB flights (y = 220..360 m) also see real bamboo canopy!
        (-120.0, 560.0, terr.y_max + 6.0, 380.0, 13.5, 5.0),
    ]

    for zi, (x0, x1, y0, y1, step, jit) in enumerate(zones):
        xs_arr = np.arange(x0, x1, step)
        ys_arr = np.arange(y0, y1, step)
        for gx in xs_arr:
            for gy in ys_arr:
                if zi == 1 and (-70.0 <= gx <= dist_ab + 130.0) and (-90.0 <= gy <= 90.0):
                    continue
                if zi == 2 and (-140.0 <= gx <= dist_ab + 200.0) and (-155.0 <= gy <= 175.0):
                    continue
                px = float(gx + rng.uniform(-jit, jit))
                py = float(gy + rng.uniform(-jit, jit))

                if any(math.hypot(px - cx, py - cy) < r for cx, cy, r in clear_pts):
                    continue
                if -60.0 < px < 66.0 and -10.0 < py < -1.8:
                    continue
                if zi < 3 and _point_near_roads(px, py, road_segs, thresh_m=3.2):
                    continue

                in_hero = (terr.x_min <= px <= terr.x_max) and (terr.y_min <= py <= terr.y_max)
                pz_gnd = float(terr.sample_ground_v26(px, py)[0])
                pz = pz_gnd - 0.15

                if in_hero:
                    ci = int(np.clip(round((px - terr.x_min) / (terr.x_max - terr.x_min) * (nx1 - 1)), 0, nx1 - 1))
                    ri = int(np.clip(round((py - terr.y_min) / (terr.y_max - terr.y_min) * (ny1 - 1)), 0, ny1 - 1))
                    chm_h = float(terr.chm_1m[ri, ci])
                    is_bam = int(terr.bamboo_mask_1m[ri, ci]) > 0
                    rw_pt = float(bilinear_sample(terr.radar_weight_3m, terr.x_min, terr.x_max, terr.y_min, terr.y_max, px, py)[0])
                    z_surf_pt = float(bilinear_sample(terr.z_surf_emp_3m, terr.x_min, terr.x_max, terr.y_min, terr.y_max, px, py)[0])

                    # Key v2.6 alignment: covered area crown top = z_surf_emp, uncovered = z_gnd + chm_1m
                    if rw_pt >= 0.2:
                        h_target = rw_pt * max(0.0, z_surf_pt - pz_gnd) + (1.0 - rw_pt) * chm_h
                    else:
                        h_target = chm_h
                else:
                    # North valley extension: natural mountain bamboo forest ~7-11 m
                    chm_h = float(rng.uniform(6.5, 11.5)) if rng.random() < 0.72 else 0.0
                    is_bam = rng.random() < 0.75
                    rw_pt = 0.0
                    z_surf_pt = pz_gnd + chm_h
                    h_target = chm_h

                if chm_h >= 2.0 and h_target >= 2.2:
                    if in_hero and rw_pt >= 0.5:
                        # Tight adherence to empirical radar surface (no upward overshoot!)
                        h = float(np.clip(h_target * rng.uniform(0.94, 1.02), 2.3, 21.0))
                        covered_top_errs.append((pz_gnd + h) - z_surf_pt)
                    else:
                        h = float(np.clip(h_target * rng.uniform(0.88, 1.10), 2.5, 21.0))
                    if is_bam or rng.random() < 0.72:
                        mesh = bam_meshes[int(rng.integers(0, len(bam_meshes)))]
                        xy_scale = h * float(rng.uniform(0.56, 0.76))
                        name = f"Bam_{count_tree}"
                    elif rng.random() < 0.30:
                        mesh = fir_meshes[0]
                        xy_scale = h * float(rng.uniform(0.60, 0.82))
                        name = f"Fir_{count_tree}"
                    else:
                        mesh = broad_meshes[int(rng.integers(0, len(broad_meshes)))]
                        xy_scale = h * float(rng.uniform(0.80, 1.12))
                        name = f"Brd_{count_tree}"
                    rx_i = float(rng.uniform(-0.06, 0.06))
                    ry_i = float(rng.uniform(-0.06, 0.06))
                    rz_i = float(rng.uniform(0.0, 2.0 * math.pi))
                    if batch_forest:
                        batched_buckets.setdefault(mesh.name, (mesh, []))[1].append(
                            (px, py, pz, rx_i, ry_i, rz_i, xy_scale, xy_scale, h)
                        )
                    else:
                        o = bpy.data.objects.new(name, mesh)
                        o.location = (px, py, pz); o.scale = (xy_scale, xy_scale, h); o.rotation_euler = (rx_i, ry_i, rz_i)
                        forest_col.objects.link(o)
                    count_tree += 1
                elif zi == 0 and math.hypot(px - pad_a[0], py - pad_a[1]) > 12.0 and rng.random() < 0.18:
                    sh = float(rng.uniform(0.65, 1.8))
                    smesh = shrub_meshes[int(rng.integers(0, len(shrub_meshes)))]
                    srz = float(rng.uniform(0.0, 2.0 * math.pi))
                    if batch_forest:
                        batched_buckets.setdefault(smesh.name, (smesh, []))[1].append(
                            (px, py, pz_gnd - 0.05, 0.0, 0.0, srz, sh * 1.15, sh * 1.15, sh * 0.85)
                        )
                    else:
                        o = bpy.data.objects.new(f"Shrub_{count_shrub}", smesh)
                        o.location = (px, py, pz_gnd - 0.05); o.scale = (sh * 1.15, sh * 1.15, sh * 0.85); o.rotation_euler = (0.0, 0.0, srz)
                        forest_col.objects.link(o)
                    count_shrub += 1

    tot_polys = 0
    if batch_forest:
        for mname, (tmpl_mesh, insts) in batched_buckets.items():
            b_obj = _build_batched_mesh_from_instances(f"ForestBatch_{mname}", tmpl_mesh, insts)
            forest_col.objects.link(b_obj)
            tot_polys += len(b_obj.data.polygons)

    err_mae = float(np.mean(np.abs(covered_top_errs))) if covered_top_errs else 0.0
    print(
        f"FOREST_V26_OK: trees={count_tree}, shrubs={count_shrub}, batches={len(batched_buckets)}, "
        f"tot_polys={tot_polys}, covered_crown_vs_radar_mae={err_mae:.3f}m (n={len(covered_top_errs)})",
        flush=True,
    )
    return {
        "trees": count_tree,
        "shrubs": count_shrub,
        "batches": len(batched_buckets),
        "tot_polys": tot_polys,
        "covered_crown_vs_radar_mae_m": round(err_mae, 4),
    }


def build_roads_pads_props_v26(terr: TerrainV26, meta: dict, road_doc: dict | None, bundle_style: str = "horizontal_poles"):
    """Build Pad A props, Pad B clearing (at corrected v2.6 elevation!), draped real roads, payload, cable, and airframe arms."""
    def z_at(x: float, y: float) -> float:
        return float(terr.sample_ground_v26(x, y)[0])

    pad_a = meta["pad_A"]
    pad_b = meta["pad_B"]

    mat_concrete = make_pbr_mat("RuralConcrete", (0.30, 0.29, 0.26), roughness=0.90, spec=0.10)
    mat_dirt_road = make_pbr_mat("RuralDirtRoad", (0.19, 0.15, 0.10), roughness=0.95, spec=0.05)
    mat_tarp = make_pbr_mat("PadTarp", (0.10, 0.16, 0.26), roughness=0.68, spec=0.18)
    mat_pole_g = make_pbr_mat("CutBambooGreen", (0.21, 0.25, 0.08), roughness=0.58, spec=0.18)
    mat_pole_t = make_pbr_mat("CutBambooTan", (0.28, 0.23, 0.11), roughness=0.64, spec=0.14)
    mat_strap = make_pbr_mat("RiggingStrapYellow", (0.85, 0.62, 0.06), roughness=0.55, spec=0.15)
    mat_rope = make_pbr_mat("DyneemaRope", (0.82, 0.78, 0.56), roughness=0.72, spec=0.10)
    mat_steel = make_pbr_mat("HookSteel", (0.06, 0.065, 0.07), roughness=0.40, metallic=0.85, spec=0.40)
    mat_truck_w = make_pbr_mat("TruckWhite", (0.68, 0.70, 0.71), roughness=0.42, metallic=0.15, spec=0.35)
    mat_truck_d = make_pbr_mat("TruckDark", (0.08, 0.08, 0.09), roughness=0.68, spec=0.20)
    mat_leaf_dry = make_foliage_mat("CutBambooLeaf", (0.065, 0.145, 0.032), (0.042, 0.095, 0.022), roughness=0.75)

    # 1. Roads are authentically rendered directly by the Esri z17 aerial imagery draped on ZhushanTerrain_v26
    # (with forest corridors cleared along real segmented road polygons in populate_forest_v26),
    # eliminating any synthetic mismatched ribbon geometry!

    # 2. Pad A staging tarp (terrain-draped quad), bamboo pile (offset neatly beside road), and flatbed truck
    bm_t = bmesh.new()
    tx_c, ty_c = float(pad_a[0]), float(pad_a[1])
    tv = [
        bm_t.verts.new((tx_c - 1.6, ty_c - 1.3, z_at(tx_c - 1.6, ty_c - 1.3) + 0.04)),
        bm_t.verts.new((tx_c + 1.6, ty_c - 1.3, z_at(tx_c + 1.6, ty_c - 1.3) + 0.04)),
        bm_t.verts.new((tx_c + 1.6, ty_c + 1.3, z_at(tx_c + 1.6, ty_c + 1.3) + 0.04)),
        bm_t.verts.new((tx_c - 1.6, ty_c + 1.3, z_at(tx_c - 1.6, ty_c + 1.3) + 0.04)),
    ]
    bm_t.faces.new(tv)
    m_t = bpy.data.meshes.new("PadATarpMesh"); bm_t.to_mesh(m_t); bm_t.free()
    o_t = bpy.data.objects.new("PadATarp", m_t)
    o_t.data.materials.append(mat_tarp)
    bpy.context.collection.objects.link(o_t)

    bm_pile = bmesh.new()
    px0, py0 = pad_a[0] + 6.5, pad_a[1] - 5.2
    pz0 = z_at(px0, py0) + 0.10
    rng = random.Random(88)
    for row in range(4):
        for col in range(7 - row):
            oy = (col - (6 - row) * 0.5) * 0.18 + rng.uniform(-0.02, 0.02)
            oz = row * 0.15 + rng.uniform(-0.01, 0.01)
            lx = rng.uniform(5.2, 6.4)
            _add_pole_cylinder(
                bm_pile,
                mathutils.Vector((px0 - lx * 0.5, py0 + oy, pz0 + oz)),
                mathutils.Vector((px0 + lx * 0.5, py0 + oy + rng.uniform(-0.06, 0.06), pz0 + oz + rng.uniform(-0.03, 0.04))),
                0.068, 0.048, sides=6, mat_idx=0 if rng.random() < 0.45 else 1,
            )
    m_pile = bpy.data.meshes.new("RoadsideBambooPileMesh"); bm_pile.to_mesh(m_pile); bm_pile.free()
    m_pile.materials.append(mat_pole_g); m_pile.materials.append(mat_pole_t)
    o_pile = bpy.data.objects.new("RoadsideBambooPile", m_pile)
    bpy.context.collection.objects.link(o_pile)

    tx, ty = pad_a[0] - 9.5, pad_a[1] - 7.8
    tz = z_at(tx, ty) + 0.10
    truck_col = bpy.data.collections.new("FlatbedTruck")
    bpy.context.scene.collection.children.link(truck_col)
    for part_name, loc, scl, mat in [
        ("TruckBed", (0.0, 0.0, 0.82), (3.1, 1.72, 0.42), mat_truck_w),
        ("TruckCab", (2.15, 0.0, 1.22), (1.35, 1.66, 1.15), mat_truck_w),
        ("TruckChassis", (0.65, 0.0, 0.46), (4.2, 1.48, 0.34), mat_truck_d),
        ("TruckGlass", (2.40, 0.0, 1.42), (0.95, 1.50, 0.48), mat_truck_d),
    ]:
        bm_p = bmesh.new(); bmesh.ops.create_cube(bm_p, size=1.0)
        mp = bpy.data.meshes.new(part_name + "Mesh"); bm_p.to_mesh(mp); bm_p.free()
        po = bpy.data.objects.new(part_name, mp)
        po.location = (tx + loc[0], ty + loc[1], tz + loc[2]); po.scale = scl
        po.data.materials.append(mat)
        truck_col.objects.link(po)

    # 3. Pad B realistic forest clearing (at v2.6 elevation ~119.2 m!)
    bx, by = float(pad_b[0]), float(pad_b[1])
    bm_fel = bmesh.new()
    rng_b = random.Random(3134)
    for i in range(44):
        ang = rng_b.uniform(0.0, math.pi)
        cx_i = bx + rng_b.uniform(-4.4, 4.4)
        cy_i = by + rng_b.uniform(-4.4, 4.4)
        l_i = rng_b.uniform(2.4, 5.8)
        x0_i, y0_i = cx_i - 0.5 * l_i * math.cos(ang), cy_i - 0.5 * l_i * math.sin(ang)
        x1_i, y1_i = cx_i + 0.5 * l_i * math.cos(ang), cy_i + 0.5 * l_i * math.sin(ang)
        p0 = mathutils.Vector((x0_i, y0_i, z_at(x0_i, y0_i) + 0.08 + rng_b.uniform(0.0, 0.16)))
        p1 = mathutils.Vector((x1_i, y1_i, z_at(x1_i, y1_i) + 0.08 + rng_b.uniform(0.0, 0.20)))
        _add_pole_cylinder(bm_fel, p0, p1, 0.052, 0.034, sides=5, mat_idx=0 if i % 2 == 0 else 1)
    for i in range(18):
        tx_i = bx + rng_b.uniform(-3.8, 3.8); ty_i = by + rng_b.uniform(-3.8, 3.8)
        _add_leaf_spray(bm_fel, mathutils.Vector((tx_i, ty_i, z_at(tx_i, ty_i) + 0.15)),
                        rng_b.uniform(0, 6.28), rng_b, n_blades=6, len_range=(0.45, 0.85),
                        wid_mult_range=(0.22, 0.34), droop_range=(-0.10, 0.18), mat_choices=(2,))
    m_fel = bpy.data.meshes.new("PadBFelledBambooMesh"); bm_fel.to_mesh(m_fel); bm_fel.free()
    m_fel.materials.append(mat_pole_g); m_fel.materials.append(mat_pole_t); m_fel.materials.append(mat_leaf_dry)
    o_fel = bpy.data.objects.new("PadBFelledBamboo", m_fel)
    bpy.context.collection.objects.link(o_fel)

    # 4. Dynamic SlungBambooBundle
    bm_bun = bmesh.new()
    rng_h = random.Random(2605)
    for i in range(15):
        ox = rng_h.uniform(-0.16, 0.16); oz = rng_h.uniform(-0.15, 0.15)
        l_half = rng_h.uniform(2.35, 2.75)
        _add_pole_cylinder(bm_bun, mathutils.Vector((ox, -l_half, oz)),
                           mathutils.Vector((ox * 1.15, l_half, oz * 1.15)),
                           0.062, 0.044, sides=6, mat_idx=0 if i % 2 == 0 else 1)
    for sy in (-0.85, 0.85):
        _add_pole_cylinder(bm_bun, mathutils.Vector((0, sy - 0.05, 0)), mathutils.Vector((0, sy + 0.05, 0)), 0.23, 0.23, sides=10, mat_idx=4)
    _add_pole_cylinder(bm_bun, mathutils.Vector((0, 0, 0.40)), mathutils.Vector((0, 0, 0.12)), 0.075, 0.075, sides=8, mat_idx=2)
    m_bun = bpy.data.meshes.new("SlungBambooBundleMesh"); bm_bun.to_mesh(m_bun); bm_bun.free()
    for mm in (mat_pole_g, mat_pole_t, mat_steel, mat_leaf_dry, mat_strap):
        m_bun.materials.append(mm)
    bundle_obj = bpy.data.objects.new("SlungBambooBundle", m_bun)
    bundle_obj.location = (bx, by, z_at(bx, by) + 0.22)
    bpy.context.collection.objects.link(bundle_obj)

    # 5. Dynamic SlingCable
    bm_c = bmesh.new()
    bmesh.ops.create_cone(bm_c, cap_ends=True, cap_tris=False, segments=8, radius1=0.008, radius2=0.008, depth=1.0)
    m_c = bpy.data.meshes.new("SlingCableMesh"); bm_c.to_mesh(m_c); bm_c.free()
    cable_obj = bpy.data.objects.new("SlingCable", m_c)
    cable_obj.data.materials.append(mat_rope)
    cable_obj.location = (pad_a[0], pad_a[1], z_at(pad_a[0], pad_a[1]) - 5.0)
    bpy.context.collection.objects.link(cable_obj)

    # 6. Dynamic AirframeCornerArms: clean dark-carbon front rotor arm struts & motor hubs at outer top corners
    # (NO dithered translucent discs that cause EEVEE hashed-alpha noise ovals!)
    mat_carbon = make_pbr_mat("UAVCarbonCorner", (0.030, 0.035, 0.040), roughness=0.42, metallic=0.38, spec=0.32)
    bm_arm = bmesh.new()
    for side in (-1.0, 1.0):
        _add_pole_cylinder(bm_arm, mathutils.Vector((0.92, side * 0.36, -0.14)),
                           mathutils.Vector((1.58, side * 0.84, -0.34)), 0.018, 0.014, sides=8, mat_idx=0)
        _add_pole_cylinder(bm_arm, mathutils.Vector((1.58, side * 0.84, -0.34)),
                           mathutils.Vector((1.58, side * 0.84, -0.28)), 0.036, 0.032, sides=10, mat_idx=0)
    m_arm = bpy.data.meshes.new("AirframeCornerArmsMesh"); bm_arm.to_mesh(m_arm); bm_arm.free()
    m_arm.materials.append(mat_carbon)
    arm_obj = bpy.data.objects.new("AirframeCornerArms", m_arm)
    arm_obj.location = (pad_a[0], pad_a[1], z_at(pad_a[0], pad_a[1]) + 10.0)
    bpy.context.collection.objects.link(arm_obj)

    return bundle_obj, cable_obj, arm_obj


def configure_weather_world(scene, weather_name: str = "sichuan_clear", is_eevee: bool = True):
    """Apply Sichuan sky, sun lighting, Mist Pass aerial perspective, and AgX color management."""
    wp = WEATHER_PRESETS[weather_name]

    # Remove old sun lights if switching weather dynamically
    for o in list(bpy.data.objects):
        if o.type == "LIGHT" and o.name in ("EeveeDirectSun", "SoftSun"):
            bpy.data.objects.remove(o, do_unlink=True)

    world = scene.world or bpy.data.worlds.new("SichuanWorld_v26")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputWorld")
    bg_n = nt.nodes.new("ShaderNodeBackground")
    bg_n.inputs["Strength"].default_value = float(wp["eevee_bg_strength"] if is_eevee else wp["world_strength"])

    if wp["sky_mode"] == "nishita":
        sky = nt.nodes.new("ShaderNodeTexSky")
        sky.sky_type = "NISHITA"
        sky.sun_disc = (not is_eevee)
        sky.sun_size = math.radians(1.2)
        sky.sun_intensity = 0.88
        sky.sun_elevation = math.radians(wp["sun_elevation_deg"])
        sky.sun_rotation = math.radians(wp["sun_rotation_deg"])
        sky.air_density = float(wp["air_density"])
        sky.dust_density = float(wp["dust_density"])
        sky.ozone_density = float(wp["ozone_density"])
        nt.links.new(sky.outputs["Color"], bg_n.inputs["Color"])
        if is_eevee:
            sun_data = bpy.data.lights.new("EeveeDirectSun", type="SUN")
            sun_data.energy = float(wp["eevee_sun_energy"])
            sun_data.angle = math.radians(1.5)
            sun_data.color = (1.0, 0.96, 0.90)
            sun_data.use_shadow = True
            sun_obj = bpy.data.objects.new("EeveeDirectSun", sun_data)
            sun_obj.rotation_euler = (
                math.radians(90.0 - float(wp["sun_elevation_deg"])),
                0.0,
                math.radians(float(wp["sun_rotation_deg"])),
            )
            scene.collection.objects.link(sun_obj)
    else:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.0
        ramp.color_ramp.elements[0].color = (*wp["sky_color_low"], 1.0)
        ramp.color_ramp.elements[-1].position = 0.65
        ramp.color_ramp.elements[-1].color = (*wp["sky_color_high"], 1.0)
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bg_n.inputs["Color"])

        sun_data = bpy.data.lights.new("SoftSun", type="SUN")
        sun_data.energy = float(wp["eevee_sun_energy"] if is_eevee else wp["sun_energy"])
        sun_data.angle = math.radians(float(wp["sun_angle_deg"]))
        sun_data.color = (0.98, 0.99, 1.0)
        sun_data.use_shadow = True
        sun_obj = bpy.data.objects.new("SoftSun", sun_data)
        sun_obj.rotation_euler = (math.radians(90.0 - wp["sun_elevation_deg"]), 0.0, math.radians(wp["sun_rotation_deg"]))
        scene.collection.objects.link(sun_obj)

    nt.links.new(bg_n.outputs["Background"], out_n.inputs["Surface"])

    # Compositor Mist Pass aerial perspective
    scene.view_layers[0].use_pass_mist = True
    world.mist_settings.start = float(wp["mist_start"])
    world.mist_settings.depth = float(wp["mist_depth"])
    world.mist_settings.falloff = "QUADRATIC"

    scene.use_nodes = True
    cnt = scene.node_tree
    cnt.nodes.clear()
    rl = cnt.nodes.new("CompositorNodeRLayers")
    map_r = cnt.nodes.new("CompositorNodeMapRange")
    map_r.use_clamp = True
    map_r.inputs["From Min"].default_value = 0.0
    map_r.inputs["From Max"].default_value = 1.0
    map_r.inputs["To Min"].default_value = 0.0
    map_r.inputs["To Max"].default_value = float(wp["mist_max"])
    cnt.links.new(rl.outputs["Mist"], map_r.inputs["Value"])

    mix_mist = cnt.nodes.new("CompositorNodeMixRGB")
    mix_mist.blend_type = "MIX"
    mix_mist.inputs[2].default_value = (*wp["mist_color"], 1.0)
    cnt.links.new(map_r.outputs["Value"], mix_mist.inputs["Fac"])
    cnt.links.new(rl.outputs["Image"], mix_mist.inputs[1])

    comp = cnt.nodes.new("CompositorNodeComposite")
    cnt.links.new(mix_mist.outputs["Image"], comp.inputs["Image"])

    try:
        scene.view_settings.view_transform = "AgX"
        try:
            scene.view_settings.look = "AgX - Medium High Contrast"
        except Exception:
            scene.view_settings.look = "None"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = float(wp["eevee_exposure"] if is_eevee else wp["exposure"])


def setup_scene_and_camera_v26(
    terr: TerrainV26,
    meta: dict,
    width: int = 1920,
    height: int = 1080,
    samples: int = 8,
    weather: str = "sichuan_clear",
):
    scene = bpy.context.scene
    scene.name = "A0048_S0035_v26_Forward"

    # Default to BLENDER_EEVEE_NEXT (compatible with Blender 4.3/4.5, easily switchable to CYCLES)
    for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            scene.render.engine = eng
            break
        except TypeError:
            continue
    if hasattr(scene, "eevee"):
        for attr, val in (
            ("taa_render_samples", max(1, int(samples))),
            ("use_raytracing", False),
            ("use_shadows", True),
            ("shadow_ray_count", 1),
            ("shadow_step_count", 4),
            ("shadow_resolution_scale", 1.0),
        ):
            try:
                if hasattr(scene.eevee, attr):
                    setattr(scene.eevee, attr, val)
            except Exception:
                pass
    if hasattr(scene.render, "compositor_device"):
        try:
            scene.render.compositor_device = "GPU"
        except Exception:
            pass

    scene.render.resolution_x = int(width)
    scene.render.resolution_y = int(height)
    scene.render.resolution_percentage = 100
    scene.render.fps = 10
    scene.render.fps_base = 1.0
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    configure_weather_world(scene, weather_name=weather, is_eevee=True)

    # Single Forward FPV camera
    fwd_data = bpy.data.cameras.new("ForwardFPV")
    fwd_data.lens = float(DEFAULT_LENS_MM)
    fwd_data.sensor_width = float(DEFAULT_SENSOR_WIDTH_MM)
    fwd_data.sensor_fit = "HORIZONTAL"
    fwd_data.clip_start = 0.25
    fwd_data.clip_end = 4500.0
    cam_fwd = bpy.data.objects.new("ForwardFPV", fwd_data)
    cam_fwd.rotation_mode = "QUATERNION"
    scene.collection.objects.link(cam_fwd)
    scene.camera = cam_fwd

    # Set clean default preview pose above Pad A looking toward Pad B at -25.0 deg
    pad_a_v26 = terr.meta["pad_A_v26"]
    pose0 = compute_camera_pose([pad_a_v26[0], pad_a_v26[1], pad_a_v26[2] + 25.0], yaw_rad=0.0, pitch_deg=DEFAULT_PITCH_DEG)
    cam_fwd.location = tuple(pose0["cam_pos"])
    cam_fwd.rotation_quaternion = tuple(pose0["quat_wxyz"])

    # Verify camera pose math matches Blender matrix_world to < 1e-5
    bpy.context.view_layer.update()
    err = float(np.max(np.abs(np.asarray(cam_fwd.matrix_world) - pose0["c2w_blender"])))
    assert err < 1e-5, f"Camera matrix_world mismatch: {err}"

    scene["v26_site_id"] = meta["site_id"]
    scene["v26_elev_version"] = terr.meta["version"]
    scene["v26_pad_a_enu"] = json.dumps(terr.meta["pad_A_v26"])
    scene["v26_pad_b_enu"] = json.dumps(terr.meta["pad_B_v26"])
    scene["v26_camera_spec"] = f"forward_only;horizon_stabilized;pitch={DEFAULT_PITCH_DEG}deg;lens={DEFAULT_LENS_MM}mm;sw={DEFAULT_SENSOR_WIDTH_MM}mm;no_hud"
    return cam_fwd


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--terrain-npz", required=True)
    ap.add_argument("--roads-json", default="")
    ap.add_argument("--out-blend", required=True)
    ap.add_argument("--out-verify-json", default="")
    ap.add_argument("--weather", default="sichuan_clear", choices=list(WEATHER_PRESETS.keys()))
    ap.add_argument("--terrain-mode", default="v26_empirical", choices=["v26_empirical", "legacy_fabdem"])
    ap.add_argument("--seed", type=int, default=20261227)
    ap.add_argument("--no-batch-forest", action="store_true")
    return ap.parse_args(argv)


def main():
    t0 = time.time()
    args = parse_args()
    scene_dir = Path(args.scene_dir)
    meta = json.loads((scene_dir / "scene_meta.json").read_text())
    terr = TerrainV26(Path(args.terrain_npz))
    road_doc = json.loads(Path(args.roads_json).read_text()) if (args.roads_json and Path(args.roads_json).exists()) else None

    bpy.ops.wm.read_factory_settings(use_empty=True)
    terrain_obj = build_terrain_mesh_v26(scene_dir, terr, terrain_mode=args.terrain_mode)
    build_distant_mountain_skirt_v26(terr)
    forest_stats = populate_forest_v26(terr, meta, road_doc, seed=args.seed, batch_forest=(not args.no_batch_forest))
    bundle_obj, cable_obj, arm_obj = build_roads_pads_props_v26(terr, meta, road_doc)
    cam_fwd = setup_scene_and_camera_v26(terr, meta, weather=args.weather)

    # Pack all external images/textures cleanly inside the .blend
    bpy.ops.file.pack_all()

    out_blend = Path(args.out_blend)
    out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), compress=True)

    # Verify saved terrain mesh vertices at Pad A and Pad B
    deps = bpy.context.evaluated_depsgraph_get()
    # Raycast vertically onto terrain mesh at Pad A and Pad B to confirm exact Z alignment!
    pa = meta["pad_A"]; pb = meta["pad_B"]
    hit_a, loc_a, _, _ = terrain_obj.ray_cast((pa[0], pa[1], 400.0), (0.0, 0.0, -1.0))
    hit_b, loc_b, _, _ = terrain_obj.ray_cast((pb[0], pb[1], 400.0), (0.0, 0.0, -1.0))
    verify = {
        "site_id": meta["site_id"],
        "elev_version": terr.meta["version"],
        "terrain_mode": args.terrain_mode,
        "blender_version": bpy.app.version_string,
        "out_blend": str(out_blend),
        "blend_size_mb": round(out_blend.stat().st_size / (1024 * 1024), 2),
        "build_wall_s": round(time.time() - t0, 2),
        "packed_images": [img.name for img in bpy.data.images if img.packed_file is not None],
        "pad_A_raycast_z": round(float(loc_a.z), 4) if hit_a else None,
        "pad_A_expected_z": round(float(terr.meta["pad_A_v26"][2]), 4),
        "pad_B_raycast_z": round(float(loc_b.z), 4) if hit_b else None,
        "pad_B_expected_z": round(float(terr.meta["pad_B_v26"][2]), 4),
        "pad_B_legacy_fabdem_z": round(float(pb[2]), 4),
        "pad_B_correction_m": round(float(loc_b.z) - float(pb[2]), 3) if hit_b else None,
        "forest_stats": forest_stats,
        "camera_lens_mm": float(cam_fwd.data.lens),
        "camera_sensor_width_mm": float(cam_fwd.data.sensor_width),
        "camera_default_pitch_deg": DEFAULT_PITCH_DEG,
    }
    if args.out_verify_json:
        Path(args.out_verify_json).write_text(json.dumps(verify, indent=2, ensure_ascii=False))
    print("SCENE_V26_BUILD_DONE:", json.dumps(verify, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
