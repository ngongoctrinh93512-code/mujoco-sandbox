#!/usr/bin/env python3
"""Step 3B: Build 20 Verified Real Farmland Scenes (scenes_20/) from JL1 z18 RGB tiles,
mix_pseudo/step1500 bund/road/landcover GeoTIFFs, and multi-flight 10Hz real workdays.
Each scene has:
  - ortho.jpg (real JL1 z18 RGB orthoimage, exact ENU pixel alignment)
  - grid.npz  (bund_t040, bund_prob, road, landcover, valid, crop_mask in 0.5m local ENU)
  - real_flights.json (all real 10Hz sorties on that field-day, mode/airframe/tracks/telemetry)
  - meta.json (bounds, lat0, lon0, bund_share, workday union metrics, outer polygon)
"""
import os, sys, json, math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_bounds
from PIL import Image
from shapely.geometry import MultiPoint, Polygon, mapping
from shapely.ops import unary_union

os.environ['OMP_NUM_THREADS'] = '1'
DB = Path('/data/dji_agras_db_20261219/tables')
JL1 = Path('/data/jl1_nanping_jiangxi_spreading_z18_20261022')
OUT = Path('/data/agri_mujoco_sim/spread_v3/out')
SCENES_DIR = Path('/data/agri_mujoco_sim/spread_v3/scenes_20')
SCENES_DIR.mkdir(parents=True, exist_ok=True)

ORIGIN_SHIFT = math.pi * 6378137.0
WGS84_A = 6378137.0
WGS84_E2 = 0.00669437999014

def wgs84_m_per_deg(lat_deg):
    rad = math.radians(lat_deg)
    s, c = math.sin(rad), math.cos(rad)
    w = math.sqrt(1.0 - WGS84_E2 * s * s)
    return (WGS84_A / w * c * math.pi / 180.0, WGS84_A * (1.0 - WGS84_E2) / (w ** 3) * math.pi / 180.0)

def latlon_to_3857(lat, lon):
    mx = lon * ORIGIN_SHIFT / 180.0
    my = np.log(np.tan((90.0 + lat) * math.pi / 360.0)) * WGS84_A
    return mx, my

def tile_bounds_3857(tx, ty, z=18):
    n = 1 << z
    res_tile = 2.0 * ORIGIN_SHIFT / n
    left = -ORIGIN_SHIFT + tx * res_tile
    right = left + res_tile
    top = ORIGIN_SHIFT - ty * res_tile
    bottom = top - res_tile
    return left, bottom, right, top

def build_scene(spec):
    sid = spec['scene_id']
    sdir = SCENES_DIR / sid
    sdir.mkdir(parents=True, exist_ok=True)

    # Load all real 10Hz flights for this workday cluster
    frows = spec['flights']
    flights_data = []
    all_lats, all_lons = [], []
    for fr in frows[:12]:  # up to 12 sorties per workday bundle
        g = pq.read_table(
            DB / fr['parquet_shard'],
            filters=[('rid', '=', fr['rid'])],
            columns=['t_s', 'lat', 'lon', 'rel_h_m', 'radar_alt_m', 'vxy', 'vup',
                     'mode', 'soc_pct', 'swath_m', 'spread_on', 'spread_rate', 'spread_valve', 'disc_rpm', 'hopper_g']
        ).to_pandas().sort_values('t_s').reset_index(drop=True)
        ok = np.isfinite(g['lat']) & np.isfinite(g['lon']) & (g['lat'] > 18) & (g['lon'] > 73)
        g = g[ok].reset_index(drop=True)
        if len(g) < 100:
            continue
        on = (g['spread_on'].to_numpy(float) == 1.0)
        if on.sum() < 50:
            continue
        all_lats.append(g.loc[on, 'lat'].to_numpy(float))
        all_lons.append(g.loc[on, 'lon'].to_numpy(float))
        flights_data.append((fr, g))

    if not flights_data:
        return None

    lat_cat = np.concatenate(all_lats)
    lon_cat = np.concatenate(all_lons)
    lat0 = float(np.median(lat_cat))
    lon0 = float(np.median(lon_cat))
    m_lon, m_lat = wgs84_m_per_deg(lat0)

    # Convert active tracks to local ENU and define clean padded square/rectangular scene extent (max 280m x 280m)
    xs_all = (lon_cat - lon0) * m_lon
    ys_all = (lat_cat - lat0) * m_lat
    # Focus around the densest 90% core if workday spans multiple distant fields
    xmin = float(np.percentile(xs_all, 5)) - 25.0
    xmax = float(np.percentile(xs_all, 95)) + 25.0
    ymin = float(np.percentile(ys_all, 5)) - 25.0
    ymax = float(np.percentile(ys_all, 95)) + 25.0
    # Clamp scene size to reasonable interactive 3D extent [120m .. 260m]
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    half_w = float(np.clip(0.5 * (xmax - xmin), 60.0, 130.0))
    half_h = float(np.clip(0.5 * (ymax - ymin), 60.0, 130.0))
    xmin, xmax = round(cx - half_w), round(cx + half_w)
    ymin, ymax = round(cy - half_h), round(cy + half_h)

    cell_m = 0.5
    nx = int(round((xmax - xmin) / cell_m))
    ny = int(round((ymax - ymin) / cell_m))

    # Build EPSG:3857 bounds corresponding to our ENU box
    lon_min = lon0 + xmin / m_lon
    lon_max = lon0 + xmax / m_lon
    lat_min = lat0 + ymin / m_lat
    lat_max = lat0 + ymax / m_lat
    mx_min, my_min = latlon_to_3857(lat_min, lon_min)
    mx_max, my_max = latlon_to_3857(lat_max, lon_max)

    # 1. Stitch real JL1 z18 RGB tiles covering [lon_min..lon_max, lat_min..lat_max]
    n_z = 1 << 18
    tx0 = int(math.floor((lon_min + 180.0) / 360.0 * n_z))
    tx1 = int(math.floor((lon_max + 180.0) / 360.0 * n_z))
    ty0 = int(math.floor((1.0 - math.asinh(math.tan(math.radians(lat_max))) / math.pi) / 2.0 * n_z))
    ty1 = int(math.floor((1.0 - math.asinh(math.tan(math.radians(lat_min))) / math.pi) / 2.0 * n_z))

    # Mosaic RGB in tile space then crop cleanly to exact 3857 bounds
    t_cols = tx1 - tx0 + 1
    t_rows = ty1 - ty0 + 1
    mosaic_rgb = np.zeros((t_rows * 256, t_cols * 256, 3), dtype=np.uint8)
    tiles_found = 0
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            tp = JL1 / 'tiles' / str(tx) / f'{ty}.tile'
            if tp.exists():
                im = np.array(Image.open(tp).convert('RGB'))
                r0 = (ty - ty0) * 256
                c0 = (tx - tx0) * 256
                mosaic_rgb[r0:r0+256, c0:c0+256] = im
                tiles_found += 1

    if tiles_found == 0:
        return None

    m_left, _, _, m_top = tile_bounds_3857(tx0, ty0)
    _, m_bottom, m_right, _ = tile_bounds_3857(tx1, ty1)
    # Crop mosaic to [mx_min..mx_max, my_min..my_max] and resize to (nx, ny) -> row 0 is North (ymax)
    h_m, w_m = mosaic_rgb.shape[:2]
    px_l = int(round((mx_min - m_left) / (m_right - m_left) * w_m))
    px_r = int(round((mx_max - m_left) / (m_right - m_left) * w_m))
    px_t = int(round((m_top - my_max) / (m_top - m_bottom) * h_m))
    px_b = int(round((m_top - my_min) / (m_top - m_bottom) * h_m))
    px_l, px_r = max(0, px_l), min(w_m, px_r)
    px_t, px_b = max(0, px_t), min(h_m, px_b)
    crop_im = Image.fromarray(mosaic_rgb[px_t:px_b, px_l:px_r]).resize((nx, ny), Image.Resampling.BILINEAR)
    crop_im.save(sdir / 'ortho.jpg', quality=90)

    # 2. Sample mix_pseudo/step1500 prediction rasters (t040, prob, road, landcover) onto exact (ny, nx) grid
    # Note: row 0 = North (ymax) in GeoTIFF; we store grids with row 0 = South (ymin) for ENU indexing,
    # AND keep ortho.jpg North-up for Three.js PlaneGeometry standard UV!
    dst_transform = from_bounds(mx_min, my_min, mx_max, my_max, nx, ny)
    bund_t040 = np.full((ny, nx), 255, dtype=np.uint8)
    bund_prob = np.zeros((ny, nx), dtype=np.float32)
    road_lbl = np.full((ny, nx), 255, dtype=np.uint8)
    lc_lbl = np.zeros((ny, nx), dtype=np.uint8)

    # Find all prediction blocks overlapping our tile range
    b_ids = set()
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            bid = spec['tile_to_block'].get((tx, ty))
            if bid:
                b_ids.add(bid)

    for bid in b_ids:
        bdir = JL1 / 'predictions' / bid
        for fname, dst_arr, is_prob in [
            ('ridge_new_labels_t040.tif', bund_t040, False),
            ('ridge_new_ridge_probability_0_10000.tif', bund_prob, True),
            ('roads_labels.tif', road_lbl, False),
            ('landcover_labels.tif', lc_lbl, False),
        ]:
            fp = bdir / fname
            if not fp.exists():
                continue
            with rasterio.open(fp) as src:
                tmp = np.full((ny, nx), 0.0 if is_prob else 255, dtype=np.float32 if is_prob else np.uint8)
                reproject(
                    source=rasterio.band(src, 1),
                    destination=tmp,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=dst_transform,
                    dst_crs='EPSG:3857',
                    resampling=Resampling.bilinear if is_prob else Resampling.nearest,
                    src_nodata=255 if not is_prob else None,
                    dst_nodata=255 if not is_prob else 0.0,
                )
                if is_prob:
                    dst_arr[:] = np.maximum(dst_arr, tmp / 10000.0)
                elif fname == 'landcover_labels.tif':
                    mask = (tmp > 0) & (tmp != 255)
                    dst_arr[mask] = tmp[mask]
                else:
                    mask = (tmp != 255)
                    dst_arr[mask] = tmp[mask]

    # Flip vertically so index [iy, ix] matches ENU y = ymin + (iy + 0.5)*cell_m (South -> North)
    bund_t040_enu = bund_t040[::-1, :].copy()
    bund_prob_enu = bund_prob[::-1, :].copy()
    road_enu = road_lbl[::-1, :].copy()
    lc_enu = lc_lbl[::-1, :].copy()

    # Construct real operational boundary (convex/alpha hull of active flight footprint inside scene)
    real_flights_json = []
    union_geoms = []
    for fr, g in flights_data:
        lx = (g['lon'].to_numpy(float) - lon0) * m_lon
        ly = (g['lat'].to_numpy(float) - lat0) * m_lat
        in_box = (lx >= xmin - 10) & (lx <= xmax + 10) & (ly >= ymin - 10) & (ly <= ymax + 10)
        on_b = (g['spread_on'].to_numpy(float) == 1.0) & in_box
        if on_b.sum() < 40:
            continue
        pts = np.column_stack([lx[on_b], ly[on_b]])
        # Buffer active trajectory by half swath (3.2m) to reconstruct real worked field union
        sw_h = float(np.nanmedian(g['swath_m'])) * 0.5 if np.isfinite(g['swath_m']).any() else 3.2
        sw_h = float(np.clip(sw_h, 2.5, 4.5))
        from shapely.geometry import LineString
        if len(pts) >= 5:
            union_geoms.append(LineString(pts[::2]).buffer(sw_h))

        # Store clean 5Hz (every 2nd frame) or 10Hz telemetry for real-flight replay & evaluation
        rad_h = g['radar_alt_m'].to_numpy(float)
        rel_h = g['rel_h_m'].to_numpy(float)
        hz = np.where(np.isfinite(rad_h) & (rad_h > 0.5), rad_h, np.where(np.isfinite(rel_h), rel_h, 4.0))
        rec_rows = []
        t0 = float(g['t_s'].iloc[0])
        for k in range(0, len(g), 2):  # 5 Hz compact replay (exact 0.2s)
            if not in_box[k]:
                continue
            rec_rows.append([
                round(float(g['t_s'].iloc[k] - t0), 2),
                round(float(lx[k]), 2),
                round(float(ly[k]), 2),
                round(float(np.clip(hz[k], 0.5, 25.0)), 2),
                round(float(np.nan_to_num(g['vxy'].iloc[k], nan=0.0)), 2),
                int(g['spread_on'].iloc[k] == 1),
                round(float(np.nan_to_num(g['spread_rate'].iloc[k], nan=0.0)), 1),
                round(float(np.nan_to_num(g['spread_valve'].iloc[k], nan=0.0)), 1),
                round(float(np.nan_to_num(g['disc_rpm'].iloc[k], nan=0.0)) * 0.001, 3),
                round(float(np.nan_to_num(g['hopper_g'].iloc[k], nan=0.0)) * 0.001, 2),
                round(float(np.nan_to_num(g['soc_pct'].iloc[k], nan=0.0)), 1),
            ])
        if len(rec_rows) >= 30:
            real_flights_json.append({
                'fid': fr['fid'], 'drone_type': fr['drone_type'], 'mode': fr['mode_grp'],
                'work_date': fr['work_date'], 'swath_m': round(sw_h * 2.0, 2),
                'cols': ['t_s', 'x', 'y', 'h', 'vxy', 'on', 'disc_rpm', 'auger', 'flow_kgs', 'hopper_kg', 'soc_pct'],
                'rows': rec_rows,
            })

    if not union_geoms or not real_flights_json:
        return None

    field_poly = unary_union(union_geoms).buffer(1.0).buffer(-1.0)
    # Rasterize field_poly onto ENU grid to define active field mask (inside parcel vs outside)
    from rasterio.features import rasterize
    enu_transform = from_bounds(xmin, ymin, xmax, ymax, nx, ny)
    # Note: rasterio rasterize puts row 0 at ymax (North), so flip to South->North ENU!
    in_field_n = rasterize([(field_poly, 1)], out_shape=(ny, nx), transform=enu_transform, fill=0, dtype=np.uint8)
    in_field_enu = in_field_n[::-1, :].copy()

    # Label classes in ENU grid: 0=outside, 1=crop interior, 2=bund (ridge), 3=road
    is_bund = (bund_t040_enu == 1)
    is_road = (bund_t040_enu == 2) | (road_enu == 1) | (road_enu == 2)
    valid_px = (bund_t040_enu != 255)
    scene_class = np.zeros((ny, nx), dtype=np.uint8)
    scene_class[in_field_enu == 1] = 1
    scene_class[(in_field_enu == 1) & is_bund] = 2
    scene_class[(in_field_enu == 1) & is_road] = 3

    in_valid = (in_field_enu == 1) & valid_px
    n_in = int(in_valid.sum())
    if n_in < 400:
        return None
    bund_share = float((in_valid & is_bund).sum() / n_in)
    road_share = float((in_valid & is_road).sum() / n_in)
    crop_share = float(1.0 - bund_share - road_share)
    field_area_mu = float(in_field_enu.sum() * (cell_m ** 2) / 666.66667)

    np.savez_compressed(
        sdir / 'grid.npz',
        scene_class=scene_class,
        bund_t040=bund_t040_enu,
        bund_prob=(np.clip(bund_prob_enu, 0, 1) * 255).astype(np.uint8),
        road=road_enu,
        landcover=lc_enu,
        in_field=in_field_enu,
    )
    # Also save a compact RGBA bund+field overlay PNG (North-up!) for instant 2D/3D display
    ov = np.zeros((ny, nx, 4), dtype=np.uint8)
    sc_n = scene_class[::-1, :]
    ov[sc_n == 2] = [255, 82, 66, 175]    # bund in crisp coral-red
    ov[sc_n == 3] = [255, 200, 50, 175]   # road in amber
    # Subtle field boundary contour
    from scipy.ndimage import binary_erosion
    inf_n = (in_field_enu[::-1, :] == 1)
    edge = inf_n & (~binary_erosion(inf_n, iterations=2))
    ov[edge] = [110, 255, 190, 220]
    Image.fromarray(ov, mode='RGBA').save(sdir / 'bund_overlay.png')

    (sdir / 'real_flights.json').write_text(json.dumps(real_flights_json, separators=(',', ':')))

    # Simplify outer field polygon coordinates for planner UI
    poly_largest = field_poly if field_poly.geom_type == 'Polygon' else max(field_poly.geoms, key=lambda g: g.area)
    outer_xy = [[round(x, 2), round(y, 2)] for x, y in poly_largest.simplify(1.5).exterior.coords]

    meta = {
        'scene_id': sid,
        'title': spec['title'],
        'region': spec['region'],
        'block_id': spec['block_id'],
        'work_date': spec['work_date'],
        'airframe': spec['drone_type'],
        'dominant_mode': spec['mode_grp'],
        'lat0': round(lat0, 6), 'lon0': round(lon0, 6),
        'bounds_enu': [float(xmin), float(xmax), float(ymin), float(ymax)],
        'width_m': float(xmax - xmin), 'height_m': float(ymax - ymin),
        'cell_m': cell_m, 'nx': nx, 'ny': ny,
        'field_area_mu': round(field_area_mu, 2),
        'bund_share_pct': round(bund_share * 100.0, 2),
        'road_share_pct': round(road_share * 100.0, 2),
        'crop_share_pct': round(crop_share * 100.0, 2),
        'n_real_flights': len(real_flights_json),
        'outer_polygon_xy': outer_xy,
    }
    (sdir / 'meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return meta


if __name__ == '__main__':
    df = pd.read_parquet(OUT / 'jl1_matched_spread_flights.parquet')
    sub = df[df['drone_type'].isin(['T100S', 'T70P', 'T60']) & df['mode_grp'].isin(['auto', 'manual']) & (df['jl1_cov'] >= 0.95) & (df['n_on'] >= 200)].copy()

    blocks = json.loads((JL1 / 'blocks.json').read_text())
    tile_to_block = {}
    for b in blocks:
        for tx, ty in b['coords']:
            tile_to_block[(tx, ty)] = b['id']

    # Group workdays and select 20 diverse high-value scenes:
    # 6 Pucheng Auto (T100S/T70P/T60), 6 Pucheng Manual (T70P/T100S), 5 Jiangxi Auto (T100S/T70P/T60), 3 Jiangxi Manual
    wd = sub.groupby(['block_id', 'work_date', 'account', 'drone_type', 'mode_grp', 'prov', 'city']).agg(
        n_flights=('fid', 'count'),
        lat=('lat_med', 'median'), lon=('lon_med', 'median'),
    ).reset_index()
    wd = wd[wd['n_flights'] >= 3].copy()
    # Tag Pucheng region by coordinates (lat 27.5-28.15, lon 118.0-118.8) since some manual rows had blank prov
    wd['region'] = np.where((wd['lat'].between(27.0, 28.2)) & (wd['lon'].between(117.8, 118.9)), '福建南平·浦城丘陵', '江西上饶·鄱阳平原')

    chosen = []
    buckets = [
        ('福建南平·浦城丘陵', 'manual', 7),
        ('福建南平·浦城丘陵', 'auto', 6),
        ('江西上饶·鄱阳平原', 'auto', 5),
        ('江西上饶·鄱阳平原', 'manual', 2),
    ]
    used_blocks = set()
    for reg, mode, k in buckets:
        cand = wd[(wd['region'] == reg) & (wd['mode_grp'] == mode)].sort_values('n_flights', ascending=False)
        # Try to diversify airframes and blocks
        cnt = 0
        for _, r in cand.iterrows():
            if r['block_id'] in used_blocks:
                continue
            used_blocks.add(r['block_id'])
            chosen.append(r)
            cnt += 1
            if cnt >= k:
                break

    specs = []
    for i, r in enumerate(chosen, 1):
        fls = sub[
            (sub['block_id'] == r['block_id'])
            & (sub['work_date'] == r['work_date'])
            & (sub['account'] == r['account'])
            & (sub['drone_type'] == r['drone_type'])
            & (sub['mode_grp'] == r['mode_grp'])
        ].to_dict('records')
        mode_cn = '手动' if r['mode_grp'] == 'manual' else '自动'
        sid = f'S{i:02d}_{r["drone_type"]}_{r["mode_grp"]}_{r["block_id"]}'
        specs.append({
            'scene_id': sid,
            'title': f'样区 {i:02d} · {r["region"][:4]} · {r["drone_type"]} {mode_cn}',
            'region': r['region'],
            'block_id': r['block_id'],
            'work_date': r['work_date'],
            'drone_type': r['drone_type'],
            'mode_grp': r['mode_grp'],
            'flights': fls,
            'tile_to_block': tile_to_block,
        })

    print(f'Building {len(specs)} real JL1 farmland scenes...', flush=True)
    metas = []
    for sp in specs:
        m = build_scene(sp)
        if m:
            metas.append(m)
            print(f"  [OK] {m['scene_id']} | {m['region']} | {m['width_m']:.0f}x{m['height_m']:.0f}m | area={m['field_area_mu']:.1f}亩 | bund={m['bund_share_pct']:.1f}% | flights={m['n_real_flights']}", flush=True)

    (SCENES_DIR / 'index.json').write_text(json.dumps(metas, indent=2, ensure_ascii=False))
    pd.DataFrame([{k: v for k, v in m.items() if k != 'outer_polygon_xy'} for m in metas]).to_csv(OUT / 'step3_real_scenes_index.csv', index=False)
    print(f'\nSuccessfully built {len(metas)} real JL1 farmland scenes in {SCENES_DIR}', flush=True)
