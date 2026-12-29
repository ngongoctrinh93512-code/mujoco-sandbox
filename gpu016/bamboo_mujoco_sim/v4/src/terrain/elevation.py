"""Fast terrain elevation, slope, normal, and corridor profile queries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple, Union

import numpy as np

ArrayLike = Union[float, int, np.ndarray]


class TerrainQuery:
    """Bilinear terrain query in MuJoCo local metric coordinates (z_mj = z_abs - z_origin).

    Grid convention:
        z_grid has shape (ny, nx) where:
            row index iy in [0, ny-1] maps to y = y_min + iy * dy (iy=0 is -Y / y_min)
            col index ix in [0, nx-1] maps to x = x_min + ix * dx (ix=0 is -X / x_min)
    """

    def __init__(self, scene_meta_path: Union[str, Path]) -> None:
        meta_path = Path(scene_meta_path).resolve()
        with meta_path.open("r", encoding="utf-8") as f:
            self.meta: Dict[str, Any] = json.load(f)

        z_path = Path(self.meta["z_grid_path"])
        if not z_path.is_absolute():
            z_path = meta_path.parent / z_path
        elif not z_path.exists():
            candidate = meta_path.parent / z_path.name
            if candidate.exists():
                z_path = candidate

        self.z_grid: np.ndarray = np.load(z_path).astype(np.float64)
        self.scene_id: str = str(self.meta["scene_id"])
        self.x_min: float = float(self.meta["x_min"])
        self.x_max: float = float(self.meta["x_max"])
        self.y_min: float = float(self.meta["y_min"])
        self.y_max: float = float(self.meta["y_max"])
        self.nx: int = int(self.meta["nx"])
        self.ny: int = int(self.meta["ny"])
        self.dx: float = float(self.meta["dx"])
        self.dy: float = float(self.meta["dy"])
        self.z_origin: float = float(self.meta["z_origin"])
        self.z_span: float = float(self.meta["z_span"])
        self.pad_A: Tuple[float, float, float] = tuple(float(v) for v in self.meta["pad_A"])  # type: ignore[assignment]
        self.pad_B: Tuple[float, float, float] = tuple(float(v) for v in self.meta["pad_B"])  # type: ignore[assignment]

        if self.z_grid.shape != (self.ny, self.nx):
            raise ValueError(
                f"z_grid shape {self.z_grid.shape} does not match metadata ({self.ny}, {self.nx})"
            )

        self.x_coords: np.ndarray = np.linspace(self.x_min, self.x_max, self.nx, dtype=np.float64)
        self.y_coords: np.ndarray = np.linspace(self.y_min, self.y_max, self.ny, dtype=np.float64)

        # Precompute spatial gradients for fast slope/normal queries (axis 0 is y, axis 1 is x).
        self._dz_dy, self._dz_dx = np.gradient(self.z_grid, self.dy, self.dx)

    def _bilinear_sample(
        self, field: np.ndarray, x: ArrayLike, y: ArrayLike
    ) -> Union[float, np.ndarray]:
        # Dominant path in the 500 Hz controller. Preserve the array arithmetic order.
        if isinstance(x, (float, int, np.floating)) and isinstance(y, (float, int, np.floating)):
            fx = min(max((float(x) - self.x_min) / self.dx, 0.0), self.nx - 1.0)
            fy = min(max((float(y) - self.y_min) / self.dy, 0.0), self.ny - 1.0)
            ix, iy = min(int(fx), self.nx - 2), min(int(fy), self.ny - 2)
            tx, ty = fx - ix, fy - iy
            return float((1.0-tx)*(1.0-ty)*field[iy, ix] + tx*(1.0-ty)*field[iy, ix+1]
                         + (1.0-tx)*ty*field[iy+1, ix] + tx*ty*field[iy+1, ix+1])
        is_scalar = np.ndim(x) == 0 and np.ndim(y) == 0
        x_arr, y_arr = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))

        fx = np.clip((x_arr - self.x_min) / self.dx, 0.0, float(self.nx - 1))
        fy = np.clip((y_arr - self.y_min) / self.dy, 0.0, float(self.ny - 1))

        ix = np.minimum(np.floor(fx).astype(np.int64), self.nx - 2)
        iy = np.minimum(np.floor(fy).astype(np.int64), self.ny - 2)

        tx = fx - ix
        ty = fy - iy

        v00 = field[iy, ix]
        v10 = field[iy, ix + 1]
        v01 = field[iy + 1, ix]
        v11 = field[iy + 1, ix + 1]

        out = (
            (1.0 - tx) * (1.0 - ty) * v00
            + tx * (1.0 - ty) * v10
            + (1.0 - tx) * ty * v01
            + tx * ty * v11
        )
        if is_scalar:
            return float(out.item())
        return out

    def get_elevation(self, x: ArrayLike, y: ArrayLike) -> Union[float, np.ndarray]:
        """Return terrain height z_mj (meters) via bilinear interpolation."""
        return self._bilinear_sample(self.z_grid, x, y)

    def get_elevation_abs(self, x: ArrayLike, y: ArrayLike) -> Union[float, np.ndarray]:
        """Return absolute elevation (meters above datum) via bilinear interpolation."""
        val = self.get_elevation(x, y)
        return val + self.z_origin

    def get_gradient(
        self, x: ArrayLike, y: ArrayLike
    ) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray]]:
        """Return (dz/dx, dz/dy) at (x, y)."""
        gx = self._bilinear_sample(self._dz_dx, x, y)
        gy = self._bilinear_sample(self._dz_dy, x, y)
        return gx, gy

    def get_slope_deg(self, x: ArrayLike, y: ArrayLike) -> Union[float, np.ndarray]:
        """Return terrain slope angle in degrees at (x, y)."""
        gx, gy = self.get_gradient(x, y)
        slope = np.degrees(np.arctan(np.hypot(gx, gy)))
        if np.ndim(x) == 0 and np.ndim(y) == 0:
            return float(slope)
        return slope

    def get_normal(self, x: float, y: float) -> np.ndarray:
        """Return unit upward terrain surface normal [nx, ny, nz] at scalar (x, y)."""
        gx, gy = self.get_gradient(float(x), float(y))
        n = np.array([-float(gx), -float(gy), 1.0], dtype=np.float64)
        return n / np.linalg.norm(n)

    def get_profile_along_line(
        self, x0: float, y0: float, x1: float, y1: float, step_m: float = 5.0
    ) -> Dict[str, Any]:
        """Sample elevation and slope along the line segment from (x0, y0) to (x1, y1)."""
        if step_m <= 0.0:
            raise ValueError(f"step_m must be positive, got {step_m}")
        dist = float(np.hypot(x1 - x0, y1 - y0))
        if dist == 0.0:
            s = np.array([0.0], dtype=np.float64)
            xs = np.array([float(x0)], dtype=np.float64)
            ys = np.array([float(y0)], dtype=np.float64)
        else:
            n_steps = max(2, int(np.ceil(dist / step_m)) + 1)
            s = np.linspace(0.0, dist, n_steps, dtype=np.float64)
            frac = s / dist
            xs = x0 + frac * (x1 - x0)
            ys = y0 + frac * (y1 - y0)

        zs = self.get_elevation(xs, ys)
        slopes = self.get_slope_deg(xs, ys)
        return {
            "s": s,
            "x": xs,
            "y": ys,
            "z": zs,
            "slope_deg": slopes,
            "distance_m": dist,
        }
