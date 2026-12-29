"""One rotation convention for the MuJoCo joint and signed DEM tables."""
from dataclasses import dataclass
import json
from pathlib import Path
import xml.etree.ElementTree as ET

BASE = Path(__file__).resolve().parent
CFG = json.loads((BASE / "geometry.json").read_text(encoding="utf8"))
MODEL_ID = "t100s-v3.2"
DEFAULT_DIRECTION = CFG["default_direction"]
SIGNS = {"ccw": 1, "cw": -1}  # viewed from +Z


def rotor_kwargs():
    """Geometry of the archived, covered DEM pulses in SI units."""
    r = CFG["reference_radius_m"]
    return dict(radius=r, blade_segments=CFG["vane_lines_R"], blades=CFG["vane_groups"],
                blade_height=r * CFG["height_R"], blade_thickness=r * CFG["thickness_R"],
                hub_radius=r * CFG["hub_R"], feed_radius=r * CFG["feed_radius_R"],
                feed_x=r * CFG["eccentric_R"], feed_z=r * CFG["feed_z_R"],
                diameter=CFG["granule_m"], density=CFG["density"],
                restitution=CFG["restitution"], mu=CFG["mu"],
                hood=tuple(r * CFG[k] for k in
                           ("cover_throat_R", "cover_entry_z_R", "cover_edge_z_R")))


def _vec(values):
    return " ".join(map(str, values))


@dataclass(frozen=True)
class T100SRotor:
    direction: str = DEFAULT_DIRECTION

    def __post_init__(self):
        if self.direction not in SIGNS:
            raise ValueError("Expected ccw or cw viewed from above")

    @property
    def sign(self):
        return SIGNS[self.direction]

    def make_cloud(self, cfg, control_dt):
        from .replay import RotorCloud
        return RotorCloud(cfg, control_dt, self.sign)

    def assemble(self, xml):
        """Replace only the placeholder plate. Retain inertia and emitter datum.

        Group 0 rotates. The cover and illustrative auger stay on the chassis.
        All geometry here is visual; contacts up to the rim belong to the DEM.
        """
        root = ET.fromstring(xml)
        if root.get("model") != "agri_spread_T100S":
            raise ValueError("The V3.2 rotor is for T100S spread mode only")
        chassis = root.find(".//body[@name='uav_chassis']")
        disc = chassis.find("body[@name='spreader_disc']")
        disc.remove(disc.find("geom[@name='disc_plate']"))
        disc.find("joint[@name='disc_spin_joint']").set("axis", f"0 0 {self.sign}")
        site = disc.find("site[@name='emitter_center']")
        site.set("rgba", "0 0 0 0")
        offset = list(map(float, site.get("pos").split()))
        fixed = [a + b for a, b in zip(map(float, disc.get("pos").split()), offset)]
        asset = root.find("asset")
        parts = json.loads((BASE / "assembly.json").read_text(encoding="utf8"))
        for group, name, color, _, _, vertices, faces in parts:
            key = "ds125l_" + name
            ET.SubElement(asset, "mesh", name=key, scale=".001 .001 .001",
                          vertex=_vec(vertices), face=_vec(faces))
            rgba = [(color >> shift & 255) / 255 for shift in (16, 8, 0)] + [1]
            ET.SubElement(disc if group == 0 else chassis, "geom", name=key,
                          type="mesh", mesh=key, rgba=_vec(rgba),
                          pos=_vec(offset if group == 0 else fixed),
                          contype="0", conaffinity="0", mass="0")
        return ET.tostring(root, encoding="unicode")
