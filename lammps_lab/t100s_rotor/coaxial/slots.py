"""Two opposed vane groups. Inner tips open outwards, outer tips inwards."""
import numpy as np
from ..inlet import _geometry


def sections(g):
    lines = _geometry(g["blade_segments"], g["blades"], g["radius"])
    walls = []
    for i, line in enumerate(lines):
        kind = i % 3
        if not kind:
            walls.append([*line, 0.])
            continue
        start, delta = line[:2], line[2:4]
        if kind == 2:
            start, delta = start+delta, -delta
        shoulder = 1-g["cut_fraction"][kind-1]
        foot = shoulder - .5*g["blade_thickness"]/np.linalg.norm(delta)
        if not (0 < foot < shoulder < 1 and
                0 < g["cut_height"] < g["blade_height"]-g["blade_thickness"]):
            raise ValueError("Invalid vane opening")
        for a,b,h in [(0.,foot,0.),(shoulder,1.,g["cut_height"])]:
            v = delta*(b-a)
            walls.append([*(start+a*delta),*v,1./(v@v),h])
    return np.array(walls)
