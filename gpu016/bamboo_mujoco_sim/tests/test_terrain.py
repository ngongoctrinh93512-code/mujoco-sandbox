"""Comprehensive tests and visual verification for terrain builders and TerrainQuery."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from contracts.schema import MJCF_NAMES
from src.terrain import (
    TerrainQuery,
    build_all_cases_scenes,
    build_case80505_scene,
    build_scene_from_endpoints,
)


def _look_at_xyaxes(cam_pos: np.ndarray, target: np.ndarray) -> str:
    """Compute MuJoCo camera xyaxes string looking from cam_pos toward target (+Z up)."""
    forward = target - cam_pos
    forward = forward / np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    right = right / np.linalg.norm(right)
    up = np.cross(right, forward)
    up = up / np.linalg.norm(up)
    return (
        f"{right[0]:.6f} {right[1]:.6f} {right[2]:.6f} "
        f"{up[0]:.6f} {up[1]:.6f} {up[2]:.6f}"
    )


def _raycast_terrain_accuracy(
    scene_dir: Path, n_random: int = 100, seed: int = 12345
) -> dict:
    """Load terrain.xml and verify vertical mj_ray matches TerrainQuery within < 0.5 m."""
    meta_path = scene_dir / "scene_meta.json"
    xml_path = scene_dir / "terrain.xml"
    assert meta_path.exists(), f"Missing {meta_path}"
    assert xml_path.exists(), f"Missing {xml_path}"

    tq = TerrainQuery(meta_path)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    # Check required MJCF names
    terrain_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, MJCF_NAMES["terrain_geom"])
    hfield_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_HFIELD, MJCF_NAMES["hfield"])
    site_A_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, MJCF_NAMES["site_A"])
    site_B_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, MJCF_NAMES["site_B"])
    assert terrain_geom_id >= 0, "Missing terrain_geom"
    assert hfield_id >= 0, "Missing terrain_hfield"
    assert site_A_id >= 0, "Missing pad_A site"
    assert site_B_id >= 0, "Missing pad_B site"

    # Verify site positions match scene_meta pad_A / pad_B
    np.testing.assert_allclose(data.site_xpos[site_A_id], tq.pad_A, atol=1e-3)
    np.testing.assert_allclose(data.site_xpos[site_B_id], tq.pad_B, atol=1e-3)

    # Verify hfield.png is 16-bit grayscale [0, 65535] oriented with row 0 = +Y
    hf_png = np.array(Image.open(scene_dir / "hfield.png"))
    assert hf_png.dtype == np.uint16, f"hfield.png dtype={hf_png.dtype}, expected uint16"
    assert hf_png.shape == (tq.ny, tq.nx), f"hfield.png shape={hf_png.shape}, expected {(tq.ny, tq.nx)}"
    assert int(hf_png.min()) == 0 and int(hf_png.max()) == 65535, (
        f"hfield.png range [{hf_png.min()}, {hf_png.max()}] not normalized to [0, 65535]"
    )
    expected_norm = np.clip(np.flipud(tq.z_grid) / max(tq.z_span, 1e-3), 0.0, 1.0)
    np.testing.assert_allclose(hf_png / 65535.0, expected_norm, atol=2e-5)

    # Mathematical upper bound on bilinear vs MuJoCo triangle discrepancy across entire grid
    z = tq.z_grid
    max_twist_err = float(np.max(np.abs(z[:-1, :-1] + z[1:, 1:] - z[:-1, 1:] - z[1:, :-1])) * 0.25)
    assert max_twist_err < 0.5, f"{tq.scene_id}: max_twist_err={max_twist_err:.4f} m >= 0.5 m"

    rng = np.random.default_rng(seed)
    pts = [(tq.pad_A[0], tq.pad_A[1]), (tq.pad_B[0], tq.pad_B[1])]
    margin = 1.0
    for _ in range(n_random):
        px = float(rng.uniform(tq.x_min + margin, tq.x_max - margin))
        py = float(rng.uniform(tq.y_min + margin, tq.y_max - margin))
        pts.append((px, py))

    z_start = float(tq.z_span + 500.0)
    vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    geomgroup_terrain_only = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    geomid = np.zeros(1, dtype=np.int32)

    errs_terrain = []
    for px, py in pts:
        pnt = np.array([px, py, z_start], dtype=np.float64)
        dist = mujoco.mj_ray(model, data, pnt, vec, geomgroup_terrain_only, 1, -1, geomid)
        assert dist >= 0.0, f"Terrain ray missed at ({px}, {py})"
        assert geomid[0] == terrain_geom_id, f"Hit geom {geomid[0]} instead of terrain_geom"
        z_ray = z_start - dist
        z_query = tq.get_elevation(px, py)
        errs_terrain.append(abs(z_ray - z_query))

    # Also test default geomgroup=None at pad_A and pad_B
    errs_all = []
    for px, py in pts[:2]:
        pnt = np.array([px, py, z_start], dtype=np.float64)
        dist = mujoco.mj_ray(model, data, pnt, vec, None, 1, -1, geomid)
        assert dist >= 0.0
        z_ray = z_start - dist
        z_query = tq.get_elevation(px, py)
        errs_all.append(abs(z_ray - z_query))

    max_err = float(max(errs_terrain))
    mean_err = float(np.mean(errs_terrain))
    pad_all_err = float(max(errs_all))
    assert max_err < 0.5, f"{tq.scene_id}: max raycast error {max_err:.4f} m >= 0.5 m"
    assert pad_all_err < 0.1, f"{tq.scene_id}: pad raycast error {pad_all_err:.4f} m >= 0.1 m"

    return {
        "scene_id": tq.scene_id,
        "nx": tq.nx,
        "ny": tq.ny,
        "z_span": tq.z_span,
        "distance_m": tq.meta["distance_m"],
        "dz_m": tq.meta["dz_m"],
        "max_err_m": max_err,
        "mean_err_m": mean_err,
        "pad_all_err_m": pad_all_err,
        "max_twist_err_m": max_twist_err,
    }


def _verify_vegetation_clearance(scene_dir: Path) -> int:
    """Verify bamboo clumps in case80505 strictly respect pad and corridor clearances."""
    tq = TerrainQuery(scene_dir / "scene_meta.json")
    model = mujoco.MjModel.from_xml_path(str(scene_dir / "terrain.xml"))

    pad_A = np.array(tq.pad_A[:2])
    pad_B = np.array(tq.pad_B[:2])
    ab = pad_B - pad_A
    ab_len2 = float(np.dot(ab, ab))

    stalk_count = 0
    for gid in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        if not gname or not gname.startswith("bamboo_stalk_"):
            continue
        stalk_count += 1
        pos_xy = model.geom_pos[gid, :2]
        dA = float(np.linalg.norm(pos_xy - pad_A))
        dB = float(np.linalg.norm(pos_xy - pad_B))
        t = float(np.clip(np.dot(pos_xy - pad_A, ab) / ab_len2, 0.0, 1.0))
        d_seg = float(np.linalg.norm(pos_xy - (pad_A + t * ab)))

        assert dA >= 14.0, f"{gname} too close to pad_A: {dA:.2f} m"
        assert dB >= 14.0, f"{gname} too close to pad_B: {dB:.2f} m"
        assert d_seg >= 8.0, f"{gname} too close to A-B centerline: {d_seg:.2f} m"

        if dA < 20.0 or dB < 20.0 or d_seg < 10.0:
            assert model.geom_contype[gid] == 0 and model.geom_conaffinity[gid] == 0

    assert stalk_count > 100, f"Expected representative bamboo clumps, got {stalk_count}"
    return stalk_count


def _verify_terrain_query_api(scene_dir: Path) -> None:
    """Test TerrainQuery scalar/array elevation, slope, normal, and line profile APIs."""
    tq = TerrainQuery(scene_dir / "scene_meta.json")
    zA = tq.get_elevation(tq.pad_A[0], tq.pad_A[1])
    zB = tq.get_elevation(tq.pad_B[0], tq.pad_B[1])
    assert abs(zA - tq.pad_A[2]) < 1e-4
    assert abs(zB - tq.pad_B[2]) < 1e-4

    xs = np.array([tq.pad_A[0], 0.5 * (tq.pad_A[0] + tq.pad_B[0]), tq.pad_B[0]])
    ys = np.array([tq.pad_A[1], 0.5 * (tq.pad_A[1] + tq.pad_B[1]), tq.pad_B[1]])
    zs = tq.get_elevation(xs, ys)
    assert isinstance(zs, np.ndarray) and zs.shape == (3,)
    slopes = tq.get_slope_deg(xs, ys)
    assert isinstance(slopes, np.ndarray) and slopes.shape == (3,)
    assert np.all((slopes >= 0.0) & (slopes < 85.0))

    prof = tq.get_profile_along_line(tq.pad_A[0], tq.pad_A[1], tq.pad_B[0], tq.pad_B[1], step_m=5.0)
    assert abs(prof["distance_m"] - tq.meta["distance_m"]) < 1e-3
    assert prof["s"][0] == 0.0 and abs(prof["s"][-1] - prof["distance_m"]) < 1e-6
    assert abs(prof["z"][0] - zA) < 1e-4 and abs(prof["z"][-1] - zB) < 1e-4

    t0 = time.perf_counter()
    for _ in range(1000):
        tq.get_elevation(100.0, 10.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 200.0, f"1000 scalar queries took {elapsed_ms:.1f} ms"


def _render_case80505_preview(scene_dir: Path, out_png: Path) -> None:
    """Render top-down and oblique OSMesa composite preview for visual inspection."""
    tq = TerrainQuery(scene_dir / "scene_meta.json")
    terrain_xml = scene_dir / "terrain.xml"

    target = np.array([
        0.5 * (tq.pad_A[0] + tq.pad_B[0]),
        0.5 * (tq.pad_A[1] + tq.pad_B[1]),
        0.5 * (tq.pad_A[2] + tq.pad_B[2]),
    ])
    obl_pos = np.array([target[0] - 90.0, target[1] - 250.0, target[2] + 190.0])
    obl_xyaxes = _look_at_xyaxes(obl_pos, target)

    wrapper_xml = f"""
    <mujoco model="preview_case80505">
      <visual>
        <global offwidth="1280" offheight="960"/>
      </visual>
      <include file="{terrain_xml}"/>
      <worldbody>
        <light name="preview_sun" directional="true" pos="140 -100 500" dir="-0.3 0.2 -1.0"
               diffuse="0.95 0.95 0.90" ambient="0.38 0.38 0.38"/>
        <camera name="preview_top" pos="{target[0]:.1f} 0 580" xyaxes="1 0 0 0 1 0" fovy="48"/>
        <camera name="preview_oblique" pos="{obl_pos[0]:.2f} {obl_pos[1]:.2f} {obl_pos[2]:.2f}"
                xyaxes="{obl_xyaxes}" fovy="45"/>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(wrapper_xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, height=640, width=800)
    try:
        renderer.update_scene(data, camera="preview_top")
        top_rgb = renderer.render().copy()

        renderer.update_scene(data, camera="preview_oblique")
        oblique_rgb = renderer.render().copy()
    finally:
        renderer.close()

    img_top = Image.fromarray(top_rgb)
    img_obl = Image.fromarray(oblique_rgb)
    canvas = Image.new("RGB", (1600, 680), (24, 28, 32))
    canvas.paste(img_top, (0, 40))
    canvas.paste(img_obl, (800, 40))

    draw = ImageDraw.Draw(canvas)
    draw.text((20, 12), "case80505 Top-Down (+Y Up, +X Right, A=Green Pad, B=Orange Pad)", fill=(235, 240, 235))
    draw.text((820, 12), "case80505 Oblique 3D View (Corridor A->B + Bamboo Clumps + Pads)", fill=(235, 240, 235))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def _test_shaded_relief_fallback() -> None:
    """Verify shaded relief texture fallback works cleanly when outside Sentinel-2 tile."""
    with tempfile.TemporaryDirectory() as td:
        meta = build_scene_from_endpoints(
            lonA=104.04256,
            latA=28.75817,
            lonB=104.04490,
            latB=28.75911,
            scene_id="test_fallback",
            out_dir=Path(td) / "test_fallback",
            s2_path=None,
        )
        assert meta["texture_source"] == "shaded_relief_fallback"
        res = _raycast_terrain_accuracy(Path(td) / "test_fallback", n_random=25, seed=99)
        assert res["max_err_m"] < 0.5


def main() -> None:
    print("1. Building case80505...")
    meta_80505 = build_case80505_scene()
    print(
        f"   case80505 built: grid=({meta_80505['ny']}x{meta_80505['nx']}), "
        f"dist={meta_80505['distance_m']:.2f} m, dz={meta_80505['dz_m']:.2f} m, "
        f"z_span={meta_80505['z_span']:.2f} m, clumps={meta_80505['vegetation_clump_count']}"
    )

    print("2. Building all 7 cases.json scenes...")
    cases_meta = build_all_cases_scenes()
    assert len(cases_meta) == 7, f"Expected 7 cases, got {len(cases_meta)}"
    print(f"   Built {len(cases_meta)} cases: {list(cases_meta.keys())}")

    print("3. Running MuJoCo mj_ray accuracy tests (pad_A, pad_B + 100 random pts/scene) & API checks...")
    scenes_root = Path("/data/bamboo_mujoco_sim/assets/scenes")
    all_ids = ["case80505"] + list(cases_meta.keys())
    reports = []
    for sid in all_ids:
        sdir = scenes_root / sid
        _verify_terrain_query_api(sdir)
        rep = _raycast_terrain_accuracy(sdir, n_random=100, seed=2026)
        reports.append(rep)
        print(
            f"   [{sid:10s}] grid={rep['ny']:3d}x{rep['nx']:3d} z_span={rep['z_span']:6.2f}m "
            f"dist={rep['distance_m']:7.2f}m dz={rep['dz_m']:+7.2f}m "
            f"ray_max={rep['max_err_m']:.4f}m ray_mean={rep['mean_err_m']:.4f}m "
            f"twist_bound={rep['max_twist_err_m']:.4f}m pad_err={rep['pad_all_err_m']:.4f}m"
        )

    print("4. Verifying case80505 bamboo clump clearance & collision filtering...")
    stalks = _verify_vegetation_clearance(scenes_root / "case80505")
    print(f"   Verified {stalks} representative bamboo clumps (strictly outside 14m pads & 8m corridor).")

    print("5. Verifying shaded relief fallback...")
    _test_shaded_relief_fallback()
    print("   Shaded relief fallback passed.")

    print("6. Rendering OSMesa visual check image...")
    out_png = Path("/data/bamboo_mujoco_sim/outputs/_test_terrain_case80505.png")
    _render_case80505_preview(scenes_root / "case80505", out_png)
    assert out_png.exists() and out_png.stat().st_size > 10_000
    print(f"   Saved visual render: {out_png} ({out_png.stat().st_size} bytes)")

    overall_max = max(r["max_err_m"] for r in reports)
    overall_twist = max(r["max_twist_err_m"] for r in reports)
    print(
        f"ALL TERRAIN TESTS PASSED! Worst-case raycast error across all 8 scenes = {overall_max:.4f} m "
        f"(global twist upper bound = {overall_twist:.4f} m < 0.5 m)."
    )


if __name__ == "__main__":
    main()
