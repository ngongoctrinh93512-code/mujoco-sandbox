# -*- coding: utf-8 -*-
"""公共模块: 轨迹解析/距离/DEM采样 — 所有后续脚本统一 import 此处。
to_polylines 经 W2/W2c 实证(对象dtype嵌套数组须逐点vstack)。"""
import math
import numpy as np

R_E = 6371000.0


def hav(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = (np.radians(np.asarray(x, dtype=float))
                              for x in (lon1, lat1, lon2, lat2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * R_E * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _pts(x):
    try:
        arr = np.asarray(x, dtype=float)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            return arr[:, :2]
    except (ValueError, TypeError):
        pass
    try:
        arr = np.vstack([np.asarray(pt, dtype=float) for pt in x])
        if arr.ndim == 2 and arr.shape[1] >= 2:
            return arr[:, :2]
    except Exception:
        return None
    return None


def to_polylines(parts):
    for seg in parts:
        a = _pts(seg)
        if a is not None and len(a) >= 3:
            yield a
            continue
        try:
            for sub in seg:
                b = _pts(sub)
                if b is not None and len(b) >= 3:
                    yield b
        except TypeError:
            pass


def line_profile(Z, T, p0, p1, step_px=1.0):
    """沿 p0→p1 直线按像元步采样 DEM。返回 (s_m 一维, z 一维, grade 一维)。"""
    (c0, r0) = ~T * (p0[0], p0[1])
    (c1, r1) = ~T * (p1[0], p1[1])
    n = max(2, int(max(abs(r1 - r0), abs(c1 - c0)) / step_px) + 1)
    ts = np.linspace(0, 1, n)
    rows = r0 + ts * (r1 - r0)
    cols = c0 + ts * (c1 - c0)
    ri = np.rint(rows).astype(int)
    ci = np.rint(cols).astype(int)
    ok = ((ri >= 0) & (ri < Z.shape[0]) & (ci >= 0) & (ci < Z.shape[1]))
    ri, ci, ts = ri[ok], ci[ok], ts[ok]
    z = Z[ri, ci]
    MX = abs(T.a) * 111320.0 * math.cos(math.radians((p0[1] + p1[1]) / 2))
    MY = abs(T.e) * 110574.0
    s = ts * math.hypot((c1 - c0) * MX, (r1 - r0) * MY)
    g = np.abs(np.diff(z)) / np.maximum(np.diff(s), 1e-6)
    return s, z, g
