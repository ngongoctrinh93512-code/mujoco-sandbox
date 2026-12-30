"""Select the exact plan-view rails of GPU016 V6, independent of its contact law."""
from pathlib import Path
import json
import re
import numpy as np
from t100s_rotor.coaxial.geometry import rotor_kwargs
from t100s_rotor.inlet import _geometry

ROOT = Path(__file__).resolve().parent
V6 = json.loads((ROOT/"v6_physics.json").read_text(encoding="utf8"))
CASES = ("original", "rails", "v6_low", "v6", "v6_open")


def rails(g):
    source = (ROOT/"v6_rails.txt").read_text()
    points = [tuple(map(float, xy)) for xy in re.findall(r"(?:pt\(|\{)(-?\.\d+),(-?\.\d+)[\)}]", source)]
    assert len(points)==8 and "j<3" in source
    lines = _geometry([points[:2],points[2:]],3,g["radius"])
    assert lines.shape==(18,5)
    return np.column_stack([lines,np.zeros(len(lines))])


def geometry(case):
    if case not in CASES:
        raise ValueError(case)
    g = rotor_kwargs()
    g.update(v6_body=case in ("v6","v6_low","v6_open"),v6_rails=case!="original")
    if g["v6_rails"]:
        # The V6 top centreline is at 20 mm, with a 1.25 mm rounded tip.
        t = V6["vane_thickness_m"]
        g.update(blade_thickness=t,blade_height=V6["vane_height_m"]+t/2)
    if g["v6_body"]:
        assert V6["chute_offset_m"]==0.
        tube,hub = V6["feed_radius_m"],V6["shaft_R_m"]
        g.update(radius=V6["disc_R_m"],hub_radius=hub,hub_steps=[],
                 fixed_axle=[hub,0.,.085],
                 # layout checks upper clearance; V6 has no roof.
                 hood=(tube,.085,V6["bottom_z_m"]))
        if case in ("v6","v6_open"):
            g.update(feed_z=V6["disc_feed_z_m"],feed_radius=tube)
    g['absorber'] = .85 if case=='v6_open' else .085
    return g
