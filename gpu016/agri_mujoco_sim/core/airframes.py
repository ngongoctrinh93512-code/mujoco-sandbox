"""DJI Agras airframe specifications calibrated to 2.51M 10Hz real spreading & spraying rows."""
from __future__ import annotations

from typing import Any, Dict

# All power & actuator defaults are anchored to /data/agri_mujoco_sim/data_10hz/empirical_10hz_calibration.json
# (909 spreading flights = 1.18M 10Hz rows; 545 spraying flights = 1.34M 10Hz rows)
# plus Zhushan V5.0 LiPo & T100/T100S/T70 reference anchors.
AIRFRAME_SPECS: Dict[str, Dict[str, Any]] = {
    'T100S': {
        'empty_kg': 54.9,
        'spread_cap_kg': 90.0,        # DS125L / large hopper practical load
        'spray_cap_kg': 88.0,         # 80-88 L liquid tank (real 10Hz flights observe up to 88.6 kg!)
        'nominal_kwh': 2.1525,
        'wh_per_pp_high': 20.4,       # Real 10Hz median: 20.36 (spread) / 20.75 (spray) / 20.4 (Zhushan V5)
        'wh_per_pp_low': 18.0,
        'soc_knee_pct': 55.0,
        'rotor_config': 'coaxial_quad',
        'n_rotors': 8,
        'rotor_radius_m': 0.72,       # 57-inch coaxial rotors (~1.44m diameter)
        'arm_length_m': 1.25,
        'rotor_disk_area_m2': 4.0 * 3.141592653589793 * (0.72 ** 2),  # 4 coaxial pairs effective disk area
        'v_cruise_spread_ms': 7.5,    # Real 10Hz p50 = 7.34 m/s (IQR 5.5-10.0)
        'v_cruise_spray_ms': 4.5,     # Real 10Hz p50 = 4.31 m/s (IQR 3.7-4.9)
        'v_max_ms': 13.8,
        'v_up_max_ms': 4.0,
        'v_dn_max_ms': 3.5,
        'default_swath_m': 8.0,
        'spreader': {
            'type': 'auger_disc',
            'disc_radius_m': 0.20,
            'disc_z_offset_m': -0.45,
            'default_disc_rpm': 1100.0,
            'min_disc_rpm': 400.0,
            'max_disc_rpm': 1300.0,
            'k_mass_per_auger_rpm_kg_s': 0.010439,  # Calibrated from 428 T100S 10Hz flights
            'max_discharge_kg_s': 6.67,             # 400 kg/min official T100S spec
            'tau_feed_rise_s': 1.1,                 # Calibrated from 1,978 step transitions
            'tau_feed_fall_s': 0.45,
            'tau_disc_spinup_s': 0.8,
        },
        'sprayer': {
            'type': 'dual_centrifugal',
            'n_nozzles': 4,
            'boom_span_m': 2.1,
            'nozzle_z_offset_m': -0.35,
            'nozzle_positions_body': [
                (-0.85, -0.95, -0.35),
                (-0.85,  0.95, -0.35),
                ( 0.85, -0.95, -0.35),
                ( 0.85,  0.95, -0.35),
            ],
            'max_flow_l_min': 40.0,                 # T100S dual-pump max (real 10Hz median ~20-30 L/min)
            'default_flow_l_min': 20.0,
            'k_mass_per_pump_rpm_kg_s': 8.5e-5,     # Calibrated from 521 T100S 10Hz flights
            'tau_pump_rise_s': 0.8,                 # Calibrated from 3,865 step transitions
            'tau_pump_fall_s': 0.35,
            'default_nozzle_rpm': 11000.0,          # Centrifugal atomizing disc RPM (6000-18000 rpm)
            'min_nozzle_rpm': 5000.0,
            'max_nozzle_rpm': 18000.0,
        },
        'power_spread': {
            'k_ind_hover': 13.8658,
            'k_ind_fwd': 7.6714,
            'p_profile_kw': 0.6860,
            'c_parasite_kw_per_1000v3': 0.12,
            'eta_climb_inv': 0.95,
            'eta_descent': 0.35,
            'p_aux_active_kw': 0.22,
        },
        'power_spray': {
            'k_ind_hover': 13.0210,
            'k_ind_fwd': 6.5765,
            'p_profile_kw': 0.5343,
            'c_parasite_kw_per_1000v3': 0.1956,
            'eta_climb_inv': 0.95,
            'eta_descent': 0.35,
            'p_aux_active_kw': 0.2775,
        },
        'inertia_empty_diag': (14.5, 14.5, 26.0),
        'body_rgba': '0.16 0.20 0.24 1',
        'accent_rgba': '0.95 0.55 0.10 1',
    },
    'T100': {
        'empty_kg': 64.9,
        'spread_cap_kg': 83.4,
        'spray_cap_kg': 75.0,
        'nominal_kwh': 2.1525,
        'wh_per_pp_high': 20.4,
        'wh_per_pp_low': 18.0,
        'soc_knee_pct': 55.0,
        'rotor_config': 'coaxial_quad',
        'n_rotors': 8,
        'rotor_radius_m': 0.72,
        'arm_length_m': 1.25,
        'rotor_disk_area_m2': 4.0 * 3.141592653589793 * (0.72 ** 2),
        'v_cruise_spread_ms': 7.0,
        'v_cruise_spray_ms': 4.6,
        'v_max_ms': 13.3,
        'v_up_max_ms': 4.0,
        'v_dn_max_ms': 3.5,
        'default_swath_m': 7.5,
        'spreader': {
            'type': 'auger_disc',
            'disc_radius_m': 0.20,
            'disc_z_offset_m': -0.45,
            'default_disc_rpm': 1100.0,
            'min_disc_rpm': 400.0,
            'max_disc_rpm': 1300.0,
            'k_mass_per_auger_rpm_kg_s': 0.0104,
            'max_discharge_kg_s': 6.67,
            'tau_feed_rise_s': 1.1,
            'tau_feed_fall_s': 0.45,
            'tau_disc_spinup_s': 0.8,
        },
        'sprayer': {
            'type': 'dual_centrifugal',
            'n_nozzles': 4,
            'boom_span_m': 2.1,
            'nozzle_z_offset_m': -0.35,
            'nozzle_positions_body': [
                (-0.85, -0.95, -0.35),
                (-0.85,  0.95, -0.35),
                ( 0.85, -0.95, -0.35),
                ( 0.85,  0.95, -0.35),
            ],
            'max_flow_l_min': 30.0,
            'default_flow_l_min': 16.5,
            'k_mass_per_pump_rpm_kg_s': 6.6e-5,     # Calibrated from T100 10Hz flights
            'tau_pump_rise_s': 0.9,
            'tau_pump_fall_s': 0.35,
            'default_nozzle_rpm': 11000.0,
            'min_nozzle_rpm': 5000.0,
            'max_nozzle_rpm': 18000.0,
        },
        'power_spread': {
            'k_ind_hover': 14.2,
            'k_ind_fwd': 7.9,
            'p_profile_kw': 0.72,
            'c_parasite_kw_per_1000v3': 0.14,
            'eta_climb_inv': 0.95,
            'eta_descent': 0.35,
            'p_aux_active_kw': 0.22,
        },
        'power_spray': {
            'k_ind_hover': 13.5,
            'k_ind_fwd': 6.9,
            'p_profile_kw': 0.60,
            'c_parasite_kw_per_1000v3': 0.20,
            'eta_climb_inv': 0.95,
            'eta_descent': 0.35,
            'p_aux_active_kw': 0.28,
        },
        'inertia_empty_diag': (16.5, 16.5, 30.0),
        'body_rgba': '0.18 0.20 0.22 1',
        'accent_rgba': '0.15 0.68 0.92 1',
    },
    'T70P': {
        'empty_kg': 63.0,
        'spread_cap_kg': 70.0,
        'spray_cap_kg': 50.0,
        'nominal_kwh': 2.15,           # Official DJI DB2160 (41Ah @ 52.22V, shared T70P/T100S)
        'wh_per_pp_high': 20.8,
        'wh_per_pp_low': 18.8,
        'soc_knee_pct': 55.0,
        'rotor_config': 'coaxial_quad',
        'n_rotors': 8,
        'rotor_radius_m': 0.70,
        'arm_length_m': 1.18,
        'rotor_disk_area_m2': 4.0 * 3.141592653589793 * (0.70 ** 2),
        'v_cruise_spread_ms': 5.5,
        'v_cruise_spray_ms': 4.5,
        'v_max_ms': 12.0,
        'v_up_max_ms': 4.0,
        'v_dn_max_ms': 3.5,
        'default_swath_m': 7.5,
        'spreader': {
            'type': 'auger_disc',
            'disc_radius_m': 0.20,
            'disc_z_offset_m': -0.44,
            'default_disc_rpm': 1000.0,
            'min_disc_rpm': 400.0,
            'max_disc_rpm': 1300.0,
            'k_mass_per_auger_rpm_kg_s': 0.012278,  # Empirically calibrated from 605 Yu Xiaowei T70P 10Hz flights (f8.8 vs f8.9)
            'max_discharge_kg_s': 6.33,             # Empirical p95 6.33 kg/s (~380 kg/min, DJI spec 400 kg/min)
            'tau_feed_rise_s': 1.0,                 # Calibrated from 2,291 T70P step-on edges (f8.5)
            'tau_feed_fall_s': 0.30,                # Calibrated from 2,418 T70P step-off edges (f8.5)
            'tau_disc_spinup_s': 0.60,              # Calibrated from 629 T70P disc spinup edges (f8.3)
            'f85_flow_scale_factor': 1.1322,        # Empirical f8.5 (g/s) -> true f8.9 scale closure factor (r=0.907)
            'ground_turnaround_s': 63.0,            # Empirical median ground reload+battery swap time (n=225 sorties)
        },
        'sprayer': {
            'type': 'dual_centrifugal',
            'n_nozzles': 2,
            'boom_span_m': 1.95,
            'nozzle_z_offset_m': -0.34,
            'nozzle_positions_body': [(-0.80, -0.92, -0.34), (-0.80, 0.92, -0.34)],
            'max_flow_l_min': 30.0,
            'default_flow_l_min': 18.0,
            'k_mass_per_pump_rpm_kg_s': 7.2e-5,
            'tau_pump_rise_s': 0.78,
            'tau_pump_fall_s': 0.32,
            'default_nozzle_rpm': 10500.0,
            'min_nozzle_rpm': 5000.0,
            'max_nozzle_rpm': 16000.0,
        },
        'power_spread': {
            'k_ind_hover': 14.3,
            'k_ind_fwd': 7.9,
            'p_profile_kw': 0.64,
            'c_parasite_kw_per_1000v3': 0.13,
            'eta_climb_inv': 0.95,
            'eta_descent': 0.35,
            'p_aux_active_kw': 0.20,
        },
        'power_spray': {
            'k_ind_hover': 13.5,
            'k_ind_fwd': 7.0,
            'p_profile_kw': 0.54,
            'c_parasite_kw_per_1000v3': 0.18,
            'eta_climb_inv': 0.95,
            'eta_descent': 0.35,
            'p_aux_active_kw': 0.25,
        },
        'inertia_empty_diag': (13.2, 13.2, 24.0),
        'body_rgba': '0.18 0.22 0.26 1',
        'accent_rgba': '0.92 0.48 0.14 1',
    },
    'T60': {
        'empty_kg': 57.5,
        'spread_cap_kg': 60.0,
        'spray_cap_kg': 50.0,
        'nominal_kwh': 1.56,
        'wh_per_pp_high': 15.2,
        'wh_per_pp_low': 13.5,
        'soc_knee_pct': 55.0,
        'rotor_config': 'coaxial_quad',
        'n_rotors': 8,
        'rotor_radius_m': 0.66,
        'arm_length_m': 1.12,
        'rotor_disk_area_m2': 4.0 * 3.141592653589793 * (0.66 ** 2),
        'v_cruise_spread_ms': 4.8,    # Real 10Hz p50 = 4.46 m/s
        'v_cruise_spray_ms': 4.5,
        'v_max_ms': 10.0,
        'v_up_max_ms': 3.8,
        'v_dn_max_ms': 3.2,
        'default_swath_m': 7.2,
        'spreader': {
            'type': 'auger_disc',
            'disc_radius_m': 0.20,
            'disc_z_offset_m': -0.42,
            'default_disc_rpm': 1000.0,             # Real 10Hz p50 = 999 rpm
            'min_disc_rpm': 400.0,
            'max_disc_rpm': 1250.0,
            'k_mass_per_auger_rpm_kg_s': 0.005225,  # Calibrated from 322 T60 10Hz flights
            'max_discharge_kg_s': 3.17,             # 190 kg/min official T60 spec
            'tau_feed_rise_s': 0.6,
            'tau_feed_fall_s': 0.35,
            'tau_disc_spinup_s': 0.6,
        },
        'sprayer': {
            'type': 'dual_centrifugal',
            'n_nozzles': 2,
            'boom_span_m': 1.85,
            'nozzle_z_offset_m': -0.32,
            'nozzle_positions_body': [
                (-0.75, -0.88, -0.32),
                (-0.75,  0.88, -0.32),
            ],
            'max_flow_l_min': 24.0,
            'default_flow_l_min': 16.0,
            'k_mass_per_pump_rpm_kg_s': 6.0e-5,
            'tau_pump_rise_s': 0.75,
            'tau_pump_fall_s': 0.30,
            'default_nozzle_rpm': 10500.0,
            'min_nozzle_rpm': 5000.0,
            'max_nozzle_rpm': 16000.0,
        },
        'power_spread': {
            'k_ind_hover': 14.8,
            'k_ind_fwd': 8.2,
            'p_profile_kw': 0.60,
            'c_parasite_kw_per_1000v3': 0.14,
            'eta_climb_inv': 0.95,
            'eta_descent': 0.35,
            'p_aux_active_kw': 0.18,
        },
        'power_spray': {
            'k_ind_hover': 14.0,
            'k_ind_fwd': 7.5,
            'p_profile_kw': 0.55,
            'c_parasite_kw_per_1000v3': 0.18,
            'eta_climb_inv': 0.95,
            'eta_descent': 0.35,
            'p_aux_active_kw': 0.22,
        },
        'inertia_empty_diag': (12.0, 12.0, 22.0),
        'body_rgba': '0.20 0.22 0.25 1',
        'accent_rgba': '0.25 0.78 0.45 1',
    },
    'T50': {
        'empty_kg': 47.0,
        'spread_cap_kg': 50.0,
        'spray_cap_kg': 40.0,
        'nominal_kwh': 1.56,
        'wh_per_pp_high': 15.2,
        'wh_per_pp_low': 13.5,
        'soc_knee_pct': 55.0,
        'rotor_config': 'coaxial_quad',
        'n_rotors': 8,
        'rotor_radius_m': 0.61,
        'arm_length_m': 1.05,
        'rotor_disk_area_m2': 4.0 * 3.141592653589793 * (0.61 ** 2),
        'v_cruise_spread_ms': 5.3,    # Real 10Hz p50 = 5.26 m/s
        'v_cruise_spray_ms': 4.5,
        'v_max_ms': 10.0,
        'v_up_max_ms': 3.5,
        'v_dn_max_ms': 3.0,
        'default_swath_m': 8.0,
        'spreader': {
            'type': 'gate_disc',
            'disc_radius_m': 0.18,
            'disc_z_offset_m': -0.40,
            'default_disc_rpm': 1300.0,             # Real 10Hz p50 = 1299 rpm
            'min_disc_rpm': 500.0,
            'max_disc_rpm': 1400.0,
            'k_mass_per_hatch_pct_kg_s': 0.018,     # 108 kg/min at 100% hatch (compound fertilizer)
            'max_discharge_kg_s': 1.80,
            'tau_feed_rise_s': 0.85,
            'tau_feed_fall_s': 0.40,
            'tau_disc_spinup_s': 0.7,
        },
        'sprayer': {
            'type': 'dual_centrifugal',
            'n_nozzles': 2,
            'boom_span_m': 1.70,
            'nozzle_z_offset_m': -0.30,
            'nozzle_positions_body': [
                (-0.70, -0.82, -0.30),
                (-0.70,  0.82, -0.30),
            ],
            'max_flow_l_min': 16.0,
            'default_flow_l_min': 12.0,
            'k_mass_per_pump_rpm_kg_s': 5.0e-5,
            'tau_pump_rise_s': 0.75,
            'tau_pump_fall_s': 0.30,
            'default_nozzle_rpm': 11000.0,
            'min_nozzle_rpm': 5000.0,
            'max_nozzle_rpm': 16000.0,
        },
        'power_spread': {
            'k_ind_hover': 15.5,
            'k_ind_fwd': 8.8,
            'p_profile_kw': 0.50,
            'c_parasite_kw_per_1000v3': 0.14,
            'eta_climb_inv': 0.95,
            'eta_descent': 0.35,
            'p_aux_active_kw': 0.15,
        },
        'power_spray': {
            'k_ind_hover': 14.8,
            'k_ind_fwd': 8.0,
            'p_profile_kw': 0.48,
            'c_parasite_kw_per_1000v3': 0.17,
            'eta_climb_inv': 0.95,
            'eta_descent': 0.35,
            'p_aux_active_kw': 0.20,
        },
        'inertia_empty_diag': (9.5, 9.5, 17.5),
        'body_rgba': '0.24 0.26 0.28 1',
        'accent_rgba': '0.92 0.30 0.28 1',
    },
}


def get_airframe_spec(airframe: str) -> Dict[str, Any]:
    if airframe not in AIRFRAME_SPECS:
        raise KeyError(f'Unknown airframe {airframe!r}; available: {list(AIRFRAME_SPECS)}')
    return AIRFRAME_SPECS[airframe]
