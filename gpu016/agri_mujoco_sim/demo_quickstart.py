"""One-click Quickstart Demo for Agri-MuJoCo (Fertilizer Spreading + Crop Spraying).

Run:
    PYTHONPATH=/data/agri_mujoco_sim OMP_NUM_THREADS=1 python demo_quickstart.py
"""
from __future__ import annotations

import json
import time

from core import build_regular_bund_scene, build_pucheng_p08882283_scene, WindConfig
from fertilizer import (
    FertilizerSpreadMuJoCoEnv,
    UniformSpreadPolicy,
    BundAwarePredictivePolicy,
    evaluate_single_pass_anchor,
)
from spraying import (
    CropSprayMuJoCoEnv,
    UniformSprayPolicy,
    DriftMitigationAdaptivePolicy,
    DropletConfig,
    CanopyProfile,
)


def main():
    print('=== [1] Fertilizer Ballistic Calibration Anchor (H=3m, 1100rpm, CV30 target=10.0m) ===')
    print(json.dumps(evaluate_single_pass_anchor(H_m=3.0, omega_rpm=1100.0, n_parcels=40000), indent=2))

    print('\n=== [2] MuJoCo 500Hz Fertilizer Spreading on Real Pucheng Plot P08882283 ===')
    sc_pucheng = build_pucheng_p08882283_scene()
    for pol in (UniformSpreadPolicy(target_kg_per_mu=20.0, swath_m=8.0), BundAwarePredictivePolicy(target_kg_per_mu=20.0, swath_m=8.0)):
        t0 = time.time()
        env = FertilizerSpreadMuJoCoEnv(
            scene=sc_pucheng, airframe='T100S', backend='mujoco',
            init_payload_kg=40.0, work_height_m=3.0, cruise_speed_ms=6.0, swath_m=8.0,
            wind_cfg=WindConfig(wind_speed_ms=2.0, wind_dir_deg=0.0),
        )
        summary = env.run_episode(pol)
        print(f'  [{pol.name}] ({time.time()-t0:.2f}s) crop_eff={summary["crop_efficiency_pct"]}% bund_loss={summary["bund_loss_pct"]}% off_target={summary["off_target_pct"]}% mass_err={summary["mass_conservation_err_kg"]}kg')

    print('\n=== [3] MuJoCo 500Hz Crop Spraying with Rice Canopy + Hot-Dry Crosswind (3.5 m/s, 32C, 45%RH) ===')
    sc_rice = build_pucheng_p08882283_scene(canopy_height_m=0.90, canopy_lai=3.5)
    for pol in (UniformSprayPolicy(target_l_per_mu=2.5, swath_m=8.0, nozzle_rpm_ratio=0.65), DriftMitigationAdaptivePolicy(target_l_per_mu=2.5, swath_m=8.0)):
        t0 = time.time()
        env = CropSprayMuJoCoEnv(
            scene=sc_rice, airframe='T100S', backend='mujoco',
            init_tank_kg=35.0, work_height_m=3.0, cruise_speed_ms=4.5, swath_m=8.0,
            wind_cfg=WindConfig(wind_speed_ms=3.5, wind_dir_deg=0.0),
            droplet_cfg=DropletConfig(temp_c=32.0, rh_pct=45.0),
            canopy=CanopyProfile(height_m=0.90, lai=3.5),
        )
        summary = env.run_episode(pol)
        dep = summary['deposition']
        can = summary['canopy_and_drift']
        print(f'  [{pol.name}] ({time.time()-t0:.2f}s) crop_eff={dep["crop_efficiency_pct"]}% off_target={dep["off_target_pct"]}% canopy={can["canopy_total_pct"]}% evap={can["evaporated_pct"]}% mass_err={summary["mass_conservation_err_kg"]}kg')


if __name__ == '__main__':
    main()
