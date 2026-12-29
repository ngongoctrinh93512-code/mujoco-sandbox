"""2D Mass Deposition Field & Crop/Bund/Off-Target Ledger for MuJoCo Fertilizer & Spray Simulators."""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
import shapely


class DepositionGrid2D:
    """High-resolution 2D ground deposition accumulator with exact Shapely crop/bund accounting."""

    def __init__(
        self,
        bounds_xy: Tuple[float, float, float, float],
        cell_size_m: float = 0.5,
        crop_geom: Any = None,
        bund_geom: Any = None,
    ) -> None:
        self.xmin, self.xmax, self.ymin, self.ymax = map(float, bounds_xy)
        self.dx = float(cell_size_m)
        self.nx = max(4, int(math.ceil((self.xmax - self.xmin) / self.dx)))
        self.ny = max(4, int(math.ceil((self.ymax - self.ymin) / self.dx)))
        self.mass_grid_kg = np.zeros((self.ny, self.nx), dtype=np.float64)

        # Precompute cell-center classification masks (vectorized Shapely 2.x)
        xs = self.xmin + (np.arange(self.nx) + 0.5) * self.dx
        ys = self.ymin + (np.arange(self.ny) + 0.5) * self.dx
        xx, yy = np.meshgrid(xs, ys)
        pts = shapely.points(xx.ravel(), yy.ravel())

        if crop_geom is not None and not crop_geom.is_empty:
            self.crop_mask = shapely.contains(crop_geom, pts).reshape(self.ny, self.nx)
        else:
            self.crop_mask = np.ones((self.ny, self.nx), dtype=bool)

        if bund_geom is not None and not bund_geom.is_empty:
            self.bund_mask = shapely.contains(bund_geom, pts).reshape(self.ny, self.nx) & (~self.crop_mask)
        else:
            self.bund_mask = np.zeros((self.ny, self.nx), dtype=bool)

        self.outside_mask = (~self.crop_mask) & (~self.bund_mask)
        self.out_of_bounds_mass_kg = 0.0

    def reset(self) -> None:
        self.mass_grid_kg.fill(0.0)
        self.out_of_bounds_mass_kg = 0.0

    def deposit(self, xy: np.ndarray, mass_kg: np.ndarray) -> None:
        if xy.shape[0] == 0:
            return
        ix = np.floor((xy[:, 0] - self.xmin) / self.dx).astype(np.int64)
        iy = np.floor((xy[:, 1] - self.ymin) / self.dx).astype(np.int64)
        in_b = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        if np.any(in_b):
            np.add.at(self.mass_grid_kg, (iy[in_b], ix[in_b]), mass_kg[in_b])
        if not np.all(in_b):
            self.out_of_bounds_mass_kg += float(mass_kg[~in_b].sum())

    def density_kg_per_mu(self) -> np.ndarray:
        """Convert cell mass (kg) to dosage density (kg / mu; 1 mu = 666.6667 m^2)."""
        cell_area = self.dx * self.dx
        return self.mass_grid_kg * (666.6666667 / cell_area)

    def summarize(self, target_kg_per_mu: float = 20.0) -> Dict[str, float]:
        crop_mass = float(self.mass_grid_kg[self.crop_mask].sum())
        bund_mass = float(self.mass_grid_kg[self.bund_mask].sum())
        outside_mass = float(self.mass_grid_kg[self.outside_mask].sum()) + self.out_of_bounds_mass_kg
        total_landed = crop_mass + bund_mass + outside_mass

        dose_grid = self.density_kg_per_mu()
        crop_vals = dose_grid[self.crop_mask]
        covered = crop_vals > (0.05 * target_kg_per_mu)
        cov_vals = crop_vals[covered] if np.any(covered) else crop_vals

        mean_all = float(crop_vals.mean()) if crop_vals.size else 0.0
        mean_cov = float(cov_vals.mean()) if cov_vals.size else 0.0
        cv_cov = float(cov_vals.std() / mean_cov * 100.0) if (cov_vals.size and mean_cov > 1e-6) else 0.0
        cv_all = float(crop_vals.std() / mean_all * 100.0) if (crop_vals.size and mean_all > 1e-6) else 0.0
        rmse_target = float(np.sqrt(np.mean((crop_vals - target_kg_per_mu) ** 2))) if crop_vals.size else 0.0

        return {
            'total_landed_kg': round(total_landed, 4),
            'crop_mass_kg': round(crop_mass, 4),
            'bund_mass_kg': round(bund_mass, 4),
            'outside_mass_kg': round(outside_mass, 4),
            'crop_efficiency_pct': round(100.0 * crop_mass / max(total_landed, 1e-9), 2),
            'bund_loss_pct': round(100.0 * bund_mass / max(total_landed, 1e-9), 2),
            'off_target_pct': round(100.0 * (bund_mass + outside_mass) / max(total_landed, 1e-9), 2),
            'crop_coverage_pct': round(100.0 * float(covered.mean()), 2) if crop_vals.size else 0.0,
            'crop_mean_kg_per_mu': round(mean_all, 3),
            'covered_mean_kg_per_mu': round(mean_cov, 3),
            'crop_cv_all_pct': round(cv_all, 2),
            'crop_cv_covered_pct': round(cv_cov, 2),
            'dosage_rmse_kg_per_mu': round(rmse_target, 3),
        }
