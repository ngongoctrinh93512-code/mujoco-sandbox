"""Piecewise planar bund and terrace profiles in a world-space vertical section."""
import numpy as np


class Terrace:
    def __init__(self, offsets, heights, axis=(1., 0.), origin=(0., 0.)):
        self.x, self.z = map(lambda v: np.asarray(v, dtype=float), (offsets, heights))
        self.origin = np.asarray(origin, dtype=float)
        axis = np.asarray(axis, dtype=float)
        if (self.x.ndim != 1 or self.x.shape != self.z.shape or len(self.x) < 2
                or not np.isfinite(self.x).all() or not np.all(np.diff(self.x) > 0)
                or not np.isfinite(self.z).all()
                or axis.shape != (2,) or self.origin.shape != (2,)
                or not np.isfinite(axis).all() or not np.linalg.norm(axis)
                or not np.isfinite(self.origin).all()):
            raise ValueError("Invalid terrain cross section")
        self.axis = axis / np.linalg.norm(axis)

    def offset(self, xy):
        return (xy - self.origin) @ self.axis

    def height(self, xy):
        return np.interp(self.offset(xy), self.x, self.z)

    def first_contact(self, a, b):
        """Earliest intersection fraction on each straight substep, even across a crest."""
        out = np.full(len(a), np.inf)
        ids = np.flatnonzero(np.minimum(a[:, 2], b[:, 2]) <= self.z.max())
        if not len(ids):
            return out
        x0, x1 = self.offset(a[ids, :2]), self.offset(b[ids, :2])
        z0 = a[ids, 2]
        dz = b[ids, 2] - z0
        dx = x1 - x0
        left = np.zeros(len(ids))
        gap = z0 - np.interp(x0, self.x, self.z)
        best = np.where(gap <= 0, 0., np.inf)
        for knot in [*self.x, None]:
            if knot is None:
                t = np.ones_like(left)
            else:
                # Traverse knots in reverse on rays going towards decreasing offsets.
                j = np.searchsorted(self.x, knot)
                edge = np.where(dx >= 0, knot, self.x[-1-j])
                t = np.divide(edge-x0, dx, out=np.zeros_like(dx), where=dx != 0)
                t = np.where((t > left) & (t < 1), t, left)
            next_gap = z0 + dz*t - np.interp(x0 + dx*t, self.x, self.z)
            cross = (gap > 0) & (next_gap <= 0) & (t > left)
            ratio = np.divide(gap, gap-next_gap, out=np.zeros_like(gap), where=cross)
            best = np.minimum(best, np.where(cross, left + ratio*(t-left), np.inf))
            left, gap = t, next_gap
        out[ids] = best
        return out
