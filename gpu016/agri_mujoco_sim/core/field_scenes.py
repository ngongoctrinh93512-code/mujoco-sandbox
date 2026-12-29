"""Agricultural field & paddy-bund scene library for MuJoCo spreading and spraying simulations."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import shapely
from shapely.geometry import Polygon, box
from shapely.ops import unary_union


@dataclass
class FieldScene:
    scene_id: str
    description: str
    bounds_xy: Tuple[float, float, float, float]
    crop_geom: Any
    bund_geom: Any
    crop_strips: List[Tuple[float, float, float, float]] = field(default_factory=list)
    bund_boxes: List[Tuple[float, float, float, float, float]] = field(default_factory=list)
    home_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.65)
    default_swath_m: float = 8.0
    default_height_m: float = 3.0
    default_speed_ms: float = 6.0
    canopy_height_m: float = 0.0
    canopy_lai: float = 0.0
    reference_waypoints_xyz: Optional[np.ndarray] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        shapely.prepare(self.crop_geom)
        if self.bund_geom is not None and not self.bund_geom.is_empty:
            shapely.prepare(self.bund_geom)

    @property
    def crop_area_m2(self) -> float:
        return float(self.crop_geom.area)

    @property
    def crop_area_mu(self) -> float:
        return float(self.crop_geom.area) / 666.6667

    @property
    def bund_area_m2(self) -> float:
        return float(self.bund_geom.area) if (self.bund_geom is not None and not self.bund_geom.is_empty) else 0.0


def build_regular_bund_scene(
    bund_width_m: float = 2.0,
    bund_height_m: float = 0.35,
    canopy_height_m: float = 0.0,
    canopy_lai: float = 0.0,
) -> FieldScene:
    """Exact 5-strip paddy field with 2m internal & perimeter bunds from Mac fertilizer package."""
    strips_x = [(-54.0, -34.0), (-32.0, -12.0), (-10.0, 10.0), (12.0, 32.0), (34.0, 54.0)]
    y0, y1 = -50.0, 50.0
    crop_polys = [box(x0, y0, x1, y1) for x0, x1 in strips_x]
    crop_geom = unary_union(crop_polys)
    outer = box(-56.0, -52.0, 56.0, 52.0)
    bund_geom = outer.difference(crop_geom)

    bund_boxes: List[Tuple[float, float, float, float, float]] = []
    bw = float(bund_width_m)
    for bx in (-55.0, -33.0, -11.0, 11.0, 33.0, 55.0):
        bund_boxes.append((bx, 0.0, 0.5 * bw, 52.0, bund_height_m))
    for by in (-51.0, 51.0):
        bund_boxes.append((0.0, by, 56.0, 0.5 * bw, bund_height_m))

    crop_strips = [(x0, x1, y0, y1) for x0, x1 in strips_x]
    return FieldScene(
        scene_id='regular_5strip_bund2m',
        description='5-strip regular paddy field (112m x 104m, 15.0 mu crop) with 2.0m bunds',
        bounds_xy=(-64.0, 64.0, -64.0, 64.0),
        crop_geom=crop_geom,
        bund_geom=bund_geom,
        crop_strips=crop_strips,
        bund_boxes=bund_boxes,
        home_xyz=(-55.0, -54.0, 0.65),
        default_swath_m=8.0,
        default_height_m=3.0,
        default_speed_ms=6.0,
        canopy_height_m=canopy_height_m,
        canopy_lai=canopy_lai,
        meta={'source': 'Mac_fertilizer_package_geometry.json', 'n_strips': 5, 'bund_m': bw},
    )


def build_pucheng_p08882283_scene(canopy_height_m: float = 0.0, canopy_lai: float = 0.0) -> FieldScene:
    """Real Fujian Pucheng Xianyang paddy plot P08882283 (~9.5 mu) with perimeter & center bund."""
    poly_xy = [(-42.0, -34.0), (39.0, -36.0), (44.0, 28.0), (12.0, 38.0), (-38.0, 33.0)]
    crop_geom = Polygon(poly_xy)
    outer_bund = crop_geom.buffer(1.8).difference(crop_geom)
    mid_bund = box(-42.0, -1.0, 44.0, 1.0).intersection(crop_geom)
    crop_net = crop_geom.difference(mid_bund)
    bund_geom = unary_union([outer_bund, mid_bund])
    bund_boxes = [(0.0, 0.0, 40.0, 1.0, 0.35)]
    return FieldScene(
        scene_id='pucheng_P08882283',
        description='Real Fujian Pucheng Xianyang paddy field P08882283 (~9.5 mu) with perimeter & center bund',
        bounds_xy=(-56.0, 56.0, -50.0, 50.0),
        crop_geom=crop_net,
        bund_geom=bund_geom,
        crop_strips=[(-38.0, 39.0, -34.0, -1.0), (-38.0, 39.0, 1.0, 33.0)],
        bund_boxes=bund_boxes,
        home_xyz=(-46.0, -38.0, 0.65),
        default_swath_m=8.0,
        default_height_m=3.5,
        default_speed_ms=5.5,
        canopy_height_m=canopy_height_m,
        canopy_lai=canopy_lai,
        meta={'serialNumber': 'P08882283', 'lat': 28.067709, 'lon': 118.516198},
    )


def build_scene_from_10hz_flight(
    traj_df,
    record_id: str,
    bund_margin_m: float = 2.0,
    canopy_height_m: float = 0.0,
    canopy_lai: float = 0.0,
) -> FieldScene:
    """Construct a MuJoCo field scene directly from a real decoded 10Hz DJI trajectory."""
    fg = traj_df[traj_df['record_id'] == record_id].reset_index(drop=True)
    act = fg[fg['is_active'] == 1]
    pts = act[['local_x_m', 'local_y_m']].dropna().to_numpy(dtype=np.float64)
    if len(pts) < 10:
        pts = fg[['local_x_m', 'local_y_m']].dropna().to_numpy(dtype=np.float64)
    swath = float(np.nanmedian(fg['swath_m'])) if fg['swath_m'].notna().any() else 8.0
    swath = float(np.clip(swath, 3.0, 12.0))
    mp = shapely.multipoints(pts)
    crop_geom = shapely.convex_hull(mp).buffer(0.45 * swath)
    bund_geom = crop_geom.buffer(bund_margin_m).difference(crop_geom)

    x_all = fg['local_x_m'].dropna().to_numpy(dtype=np.float64)
    y_all = fg['local_y_m'].dropna().to_numpy(dtype=np.float64)
    pad = max(20.0, 2.0 * swath)
    bounds = (float(x_all.min() - pad), float(x_all.max() + pad), float(y_all.min() - pad), float(y_all.max() + pad))

    h_med = float(np.nanmedian(act['alt_m'])) if len(act) else float(np.nanmedian(fg['alt_m']))
    v_med = float(np.nanmedian(act['vxy_ms'])) if len(act) else 5.0
    x_valid = fg['local_x_m'].dropna()
    y_valid = fg['local_y_m'].dropna()
    alt_valid = fg['alt_m'].dropna()
    x0 = float(x_valid.iloc[0]) if len(x_valid) else 0.0
    y0 = float(y_valid.iloc[0]) if len(y_valid) else 0.0
    h0 = float(max(0.85, alt_valid.iloc[0])) if len(alt_valid) else 3.0

    return FieldScene(
        scene_id=f'real10hz_{record_id}',
        description=f'Real 10Hz DJI flight field scene ({record_id}, swath={swath:.1f}m, H={h_med:.1f}m, v={v_med:.1f}m/s)',
        bounds_xy=bounds,
        crop_geom=crop_geom,
        bund_geom=bund_geom,
        crop_strips=[],
        bund_boxes=[],
        home_xyz=(x0, y0, h0),
        default_swath_m=swath,
        default_height_m=float(np.clip(h_med, 1.8, 25.0)),
        default_speed_ms=float(np.clip(v_med, 2.0, 12.5)),
        canopy_height_m=canopy_height_m,
        canopy_lai=canopy_lai,
        meta={'record_id': record_id, 'n_frames': len(fg)},
    )
