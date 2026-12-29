"""China lifting configurations, manual v1.2. Never infer a model from payload."""
from dataclasses import dataclass, asdict

@dataclass(frozen=True)
class Airframe:
    name: str
    empty_kg: float
    hover_min: float
    reference_pack: str
    manual: str
    takeoff_kg: float = 149.9
    sling_m: float = 10.
    voltage: float = 52.5
    capacity_Ah: float = 41.

    @property
    def Wh(self):
        return self.voltage*self.capacity_Ah

    def audit(self, payload, rig):
        return dict(**asdict(self), nominal_Wh=self.Wh, rig_proxy_kg=rig,
                    gross_kg=self.empty_kg+rig+payload,
                    over_reference_mass=bool(self.empty_kg+rig+payload>self.takeoff_kg+1e-8),
                    power_proxy="nominal Wh divided by reference hover duration")

BASE="https://dl.djicdn.com/downloads/"
END="_%E7%94%A8%E6%88%B7%E6%89%8B%E5%86%8C_v1.2_%E4%B8%AD.pdf#page="
MODELS={
    "T100":Airframe("T100",64.9,6.1,"DB2160 52.5 V variant",BASE+"t70_t100/20250926/T100"+END+"63"),
    "T100S":Airframe("T100S",54.9,5.9,"DB2212",BASE+"t100s_t70s_t55/20260128/T100S_T70S"+END+"73")
}

def profile(name):
    if name not in MODELS:
        raise ValueError(f"Unverified aircraft {name!r}. Expected T100 or T100S.")
    return MODELS[name]
