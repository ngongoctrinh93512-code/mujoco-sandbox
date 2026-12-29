import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
CFG = json.loads((BASE / "geometry.json").read_text(encoding="utf8"))
MODEL_ID = "t100s-v3.4"
DEFAULT_DIRECTION = CFG["default_direction"]
SIGNS = {"ccw": 1, "cw": -1}  # viewed from +Z


def rotor_kwargs(diameter=None, center=None):
    """Open vanes and stepped, closed shaft. All lengths in metres."""
    r = CFG["reference_radius_m"]
    x,y = CFG["feed_center_m"] if center is None else center
    width = CFG["feed_diameter_m"] if diameter is None else diameter
    return dict(feed_y=y, fixed_axle=CFG["fixed_axle_m"], hub_steps=CFG["hub_steps_m"],
                cut_height=r*CFG["height_R"]*CFG["cut_height_H"],
                cut_fraction=CFG["cut_fraction"], radius=r, blade_segments=CFG["vane_lines_R"], blades=CFG["vane_groups"],
                blade_height=r * CFG["height_R"], blade_thickness=r * CFG["thickness_R"],
                hub_radius=r * CFG["hub_R"], feed_radius=width/2,
                feed_x=x, feed_z=r * CFG["feed_z_R"],
                diameter=CFG["granule_m"], density=CFG["density"],
                restitution=CFG["restitution"], mu=CFG["mu"],
                hood=tuple(r * CFG[k] for k in
                           ("cover_throat_R", "cover_entry_z_R", "cover_edge_z_R")))
