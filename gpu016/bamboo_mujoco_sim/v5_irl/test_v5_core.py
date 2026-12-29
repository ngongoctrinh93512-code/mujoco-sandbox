"""Unit and structural integrity tests for V5.0 Layers 1 & 2."""

from __future__ import annotations

import unittest
import numpy as np
import pandas as pd

import json
from pathlib import Path

import physics_layer as pl
import rust_irl as ri
import selection_layer as sl


def _make_mock_phi() -> dict:
    return {
        "model": "T100S",
        "empty_kg": 54.9,
        "cap_kg": 93.4,
        "nominal_kwh": 2.1525,
        "v_cruise": 12.0,
        "v_up": 4.0,
        "v_dn": 4.0,
        "p_hover_kw": 10.6,
        "sortie_overhead_s": 45.0,
        "m_ref_total_kg": 124.9,
        "q_typ_kg": 72.852,
        "p_hover_ref_kw": 10.6,
        "power_blend_alpha": 0.85,
        "tau_0": 70.0,
        "c_d": 40.0,
        "c_dhp": 20.0,
        "c_dhn": 22.0,
        "c_wind": 1.0,
        "c_q": 3.5,
        "c_slope": 0.0,
        "c_elev": 0.0,
        "e_0": 220.0,
        "e_d": 95.0,
        "e_dhp": 20.0,
        "e_dhn": 32.0,
        "e_wind": 1.5,
        "e_slope": 0.0,
        "e_elev": 0.0,
        "e_scale_mult": 1.0,
    }


def _make_mock_theta(c_swap: float = 18.66, regime: str = "piece_ton") -> dict:
    return {
        "regime": regime,
        "c_swap": c_swap,
        "c_bat_yuan": 10.66,
        "beta": 0.95,
        "rev_param": 180.0 if regime == "piece_ton" else 18.0,
        "w_time": 45.0,
        "c_elec": 1.0,
        "lambda_risk": 1.6,
        "b_safe": 25.0,
        "s_risk": 5.5,
        "sigma_eps": 3.5,
        "h_pile": 0.02,
        "tau_swap_s": 90.0,
    }


class TestV5Core(unittest.TestCase):
    def test_soc_drop_inverse_and_knee_sag(self) -> None:
        e_vals = np.array([150.0, 320.0, 500.0])
        b_hi = np.full(3, 95.0)
        b_lo = np.full(3, 45.0)
        d_hi = pl.soc_drop(e_vals, b_hi, nominal_kwh=2.1525)
        d_lo = pl.soc_drop(e_vals, b_lo, nominal_kwh=2.1525)
        # Nonlinear sag below 55% knee: same energy produces larger SOC drop below 55%
        self.assertTrue(np.all(d_lo > d_hi))
        # Exact round-trip inverse
        e_rec_hi = pl.soc_drop_to_wh(b_hi, b_hi - d_hi, nominal_kwh=2.1525)
        e_rec_lo = pl.soc_drop_to_wh(b_lo, b_lo - d_lo, nominal_kwh=2.1525)
        self.assertTrue(np.allclose(e_rec_hi, e_vals, atol=1e-9))
        self.assertTrue(np.allclose(e_rec_lo, e_vals, atol=1e-9))

        # Cross-knee consistency & battery scaling
        drop_cross = pl.soc_drop(408.0 + 360.0, 75.0, nominal_kwh=2.1525)
        self.assertAlmostEqual(drop_cross, 40.0, places=6)
        drop_280 = pl.soc_drop(350.0, 90.0, nominal_kwh=2.8000)
        self.assertLess(drop_280, pl.soc_drop(350.0, 90.0, nominal_kwh=2.1525))

    def test_physics_transfer_and_energy_ordering(self) -> None:
        phi_s = _make_mock_phi()
        t_up, e_up = pl.predict_lap_physics(250.0, -80.0, 25.0, 580.0, 1.5, 72.0, phi_s)
        t_dn, e_dn = pl.predict_lap_physics(250.0, +80.0, 25.0, 580.0, 1.5, 72.0, phi_s)
        t_fl, e_fl = pl.predict_lap_physics(250.0, 0.0, 25.0, 580.0, 1.5, 72.0, phi_s)
        # Loaded climb (dh<0) > loaded descent (dh>0) > flat (dh=0)
        self.assertGreater(e_up, e_dn)
        self.assertGreater(e_dn, e_fl)
        self.assertGreater(t_up, t_fl)

        for mdl in ("T100", "T70", "Future120"):
            phi_t = pl.physics_transfer_from_t100s(phi_s, mdl)
            self.assertEqual(phi_t["model"], mdl)
            self.assertEqual(phi_t["transfer_source"], "zero_shot_t100s_momentum")
            tau_t, e_t = pl.predict_lap_physics(250.0, 0.0, 25.0, 580.0, 1.5, 60.0, phi_t)
            self.assertGreater(tau_t, 20.0)
            self.assertGreater(e_t, 20.0)

    def test_bellman_contraction_and_pmf_normalization(self) -> None:
        phi = _make_mock_phi()
        theta = _make_mock_theta()
        z = pd.DataFrame({
            "d_m": [150.0, 250.0, 420.0, 650.0],
            "dh_m": [-20.0, 0.0, 50.0, -80.0],
            "slope_far_deg": [18.0, 25.0, 32.0, 35.0],
            "elev_base_m": [500.0, 580.0, 650.0, 720.0],
            "wind_ms": [1.0, 1.5, 2.5, 3.5],
            "payload_kg": [72.0, 72.0, 72.0, 72.0],
            "b_start": [98.0, 98.0, 98.0, 98.0],
        })
        out = ri.solve_bellman(z, phi, theta)
        self.assertLess(out["bellman_max_residual"], 1e-7)
        self.assertEqual(out["V"].shape, (4, 51))
        self.assertEqual(out["p_cont"].shape, (4, 51))
        self.assertEqual(out["lap_pmf"].shape, (4, 12))
        self.assertTrue(np.allclose(out["lap_pmf"].sum(axis=1), 1.0, atol=1e-9))
        self.assertTrue(np.all(out["p_cont"][:, -1] > 0.85))
        self.assertTrue(np.all(out["p_cont"][:, 0] < 0.05))

    def test_monotonicity_in_energy_and_cswap(self) -> None:
        phi = _make_mock_phi()
        theta_lo = _make_mock_theta(c_swap=10.66)
        theta_hi = _make_mock_theta(c_swap=18.66)

        z_e = pd.DataFrame({
            "tau_s": [110.0, 110.0, 110.0],
            "e_wh": [240.0, 360.0, 520.0],
            "payload_kg": [72.0, 72.0, 72.0],
            "b_start": [98.0, 98.0, 98.0],
        })
        out_e = ri.solve_bellman(z_e, phi, theta_hi)
        el = out_e["expected_laps"]
        self.assertGreater(el[0], el[1])
        self.assertGreater(el[1], el[2])

        z_one = z_e.iloc[[1]].copy()
        out_cs_lo = ri.solve_bellman(z_one, phi, theta_lo)
        out_cs_hi = ri.solve_bellman(z_one, phi, theta_hi)
        # Higher swap cost incentivizes squeezing slightly deeper before swapping
        self.assertGreater(float(out_cs_hi["expected_laps"][0]), float(out_cs_lo["expected_laps"][0]))
        self.assertLess(float(out_cs_hi["expected_soc_end"][0]), float(out_cs_lo["expected_soc_end"][0]))

    def test_all_three_pay_regimes_valid(self) -> None:
        phi = _make_mock_phi()
        z = pd.DataFrame({
            "d_m": [250.0], "dh_m": [-29.0], "slope_far_deg": [24.0],
            "elev_base_m": [580.0], "wind_ms": [2.0], "payload_kg": [72.0],
        })
        for reg in ("piece_ton", "per_lap", "daily_wage"):
            th = _make_mock_theta(regime=reg)
            out = ri.solve_bellman(z, phi, th)
            self.assertLess(out["bellman_max_residual"], 1e-7)
            self.assertAlmostEqual(float(out["lap_pmf"].sum()), 1.0, places=9)
            self.assertGreater(float(out["expected_laps"][0]), 1.0)

    def test_finite_sample_mle_recovery_and_mujoco_policy_fn(self) -> None:
        phi = _make_mock_phi()
        true_theta = _make_mock_theta(c_swap=18.66, regime="piece_ton")
        rng = np.random.default_rng(123)
        n = 300
        d = rng.uniform(120.0, 520.0, n)
        dh = rng.uniform(-80.0, 120.0, n)
        sl = rng.uniform(10.0, 40.0, n)
        el = rng.uniform(350.0, 800.0, n)
        w = rng.uniform(0.3, 3.0, n)
        q = rng.uniform(55.0, 90.0, n)
        b_st = rng.uniform(93.0, 100.0, n)

        z_syn = pd.DataFrame({
            "range_m": d, "dh_m": dh, "slope_far": sl, "elev_base": el,
            "wind_ms": w, "payload_per_lap_kg": q, "battery_start_pct": b_st,
        })
        sol = ri.solve_bellman(z_syn, phi, true_theta)
        # Sample realized (laps, b_end) from the exact structural distribution
        laps_sim = np.empty(n, dtype=int)
        bend_sim = np.empty(n, dtype=float)
        for i in range(n):
            k = int(rng.choice(np.arange(1, 13), p=sol["lap_pmf"][i]))
            laps_sim[i] = k
            sd_k = sol["stop_dists"][i, k - 1, :]
            sd_k = sd_k / max(sd_k.sum(), 1e-12)
            b_pick = float(rng.choice(ri.SOC_GRID, p=sd_k))
            bend_sim[i] = float(np.clip(b_pick + rng.normal(0.0, 2.0), 1.0, b_st[i] - 5.0))

        z_syn["platform_laps"] = laps_sim
        z_syn["battery_end_pct"] = bend_sim
        z_syn["battery_has_measurement"] = True
        z_syn["model"] = "T100S"

        fit = ri.fit_rust_irl(z_syn, phi, regime="piece_ton", c_swap=18.66, max_sample=300, seed=42)
        self.assertTrue(np.isfinite(fit["ll_joint"]))
        self.assertGreater(fit["theta"]["rev_param"], 50.0)
        self.assertGreater(fit["theta"]["b_safe"], 14.0)

        pol_fn = ri.make_mujoco_policy_fn({"d_m": 243.0, "dh_m": -29.0, "wind_ms": 4.0, "payload_kg": 72.0}, phi, fit["theta"])
        dec_hi = pol_fn(80.0, 1, {"lap_energy_wh": 320.0})
        dec_lo = pol_fn(12.0, 5, {"lap_energy_wh": 320.0})
        self.assertEqual(dec_hi["action"], "continue")
        self.assertEqual(dec_lo["action"], "swap")
        self.assertGreater(dec_hi["p_cont"], 0.8)
        self.assertLess(dec_lo["p_cont"], 0.2)


    def test_selection_layer_and_v5_results_contract(self) -> None:
        phi = _make_mock_phi()
        th = _make_mock_theta(c_swap=18.66, regime="piece_ton")
        c_dry = float(sl.compute_ground_cost(300.0, 150.0, 28.0, wet=0))
        c_wet = float(sl.compute_ground_cost(300.0, 150.0, 28.0, wet=1))
        self.assertGreater(c_wet, c_dry)
        self.assertGreater(c_dry, 0.0)

        p_cal = sl.load_eng_params()
        p_cal["b_M0"] = 0.317
        band = sl.compute_service_distance_band(
            slope_deg=25.0,
            road_dist_m=160.0,
            wet=0,
            phi=phi,
            theta=th,
            solve_bellman_fn=ri.solve_bellman,
            predict_physics_fn=pl.predict_lap_physics,
            soc_drop_fn=pl.soc_drop,
            airframes=pl.AIRFRAMES,
            model="T100S",
            gamma=0.028,
            params=p_cal,
        )
        self.assertIsNotNone(band["d_min_m"])
        self.assertIsNotNone(band["d_max_m"])
        self.assertGreater(band["d_max_m"], band["d_min_m"])
        self.assertGreater(band["utilization_t_hr_at_250"], 0.0)

        res_path = Path("/data/bamboo_mujoco_sim/v5_irl/v5_results.json")
        self.assertTrue(res_path.exists())
        data = json.loads(res_path.read_text(encoding="utf-8"))
        self.assertEqual(data["triangle_alignment"]["n_rows_total"], 52)
        self.assertTrue(data["pay_regimes"]["piece_ton"]["ir_satisfied"])
        self.assertFalse(data["pay_regimes"]["daily_wage"]["ir_satisfied"])
        self.assertIn("airframes", data["bellman_demo"])
        self.assertEqual(set(data["bellman_demo"]["airframes"].keys()), {"T100S", "T100", "Future120"})
        for mk in ("T100S", "T100", "Future120"):
            self.assertAlmostEqual(sum(data["bellman_demo"]["airframes"][mk]["lap_pmf"]), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
