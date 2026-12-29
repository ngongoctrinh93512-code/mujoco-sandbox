"""V4.5 dataset loader extending V4.4 with zero-NaN pre-task elevation, slope, and weather columns."""
from pathlib import Path
import numpy as np
import pandas as pd

V2_PARQUET_DIR = Path("/data/bamboo_mujoco_sim/inputs/zhushan_v2")


def source(clean: bool = True) -> pd.DataFrame:
    p = next(V2_PARQUET_DIR.glob("02*parquet"))
    cols = (
        "record_id model date datetime_bjt site_id aircraft_fe pilot_fe account_fe "
        "sample_bamboo_main range_m dh_m elev_base elev_far slope_base slope_far "
        "wind_ms temp_c battery_start_pct battery_end_pct battery_used_pct "
        "battery_has_measurement platform_laps flight_s net_payload_kg "
        "net_payload_per_lap_kg base_lon base_lat far_lon far_lat"
    ).split()
    x = pd.read_parquet(p, columns=cols)
    assert x.record_id.is_unique
    x = x[x.sample_bamboo_main.eq(1) & x.model.isin(["T100", "T100S"])].copy()
    s, e = x.battery_start_pct.astype(float), x.battery_end_pct.astype(float)
    x["soc"] = (
        x.battery_has_measurement.eq(True)
        & s.gt(e)
        & e.ge(0)
        & s.le(100)
        & np.isclose(s - e, x.battery_used_pct.astype(float))
    )
    x["good"] = (
        x.platform_laps.gt(0)
        & x.net_payload_kg.gt(0)
        & x.flight_s.gt(0)
        & x.range_m.gt(10)
        & x.net_payload_per_lap_kg.between(20, 140)
    )
    g = x.groupby(["model", "date", "aircraft_fe"], observed=True)
    x["day"] = g.ngroup()
    if clean:
        x = x[g.good.transform("all")].copy()
    x["wind_ms"] = x.wind_ms.astype(float).fillna(1.0).clip(lower=0.0)
    x["elev_base"] = x.elev_base.astype(float).fillna(625.0)
    x["elev_far"] = x.elev_far.astype(float).fillna(x["elev_base"] + x["dh_m"].astype(float))
    x["slope_base"] = x.slope_base.astype(float).fillna(16.5).clip(0.0, 60.0)
    x["slope_far"] = x.slope_far.astype(float).fillna(25.8).clip(0.0, 60.0)
    x["temp_c"] = x.temp_c.astype(float).fillna(18.0)
    return x
