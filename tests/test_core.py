"""Unit and offline integration tests for plecs_wrapper."""

import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from benchmark_all_var_models import md_table
from run_sweep import already_saved, run_key
from src.ml import OMEGA, eval_metrics, impedance_error, park_dq, resample_df, rmse_z, var_features
from src.plecs import (
    extract_params,
    load_h5_runs,
    load_sample,
    load_sweep_config,
    parse_value,
    resolve_network,
    save_h5,
    slice_window,
)


def make_3ph(duration=0.2, fs=10_000, amp=325.0):
    t = np.arange(0.0, duration, 1.0 / fs)
    w = 2 * np.pi * 50
    rng = np.random.default_rng(123)
    return pd.DataFrame({
        "Time": t,
        "Signal_1": amp * np.cos(w * t) + rng.normal(0, 1e-3, len(t)),
        "Signal_2": amp * np.cos(w * t - 2 * np.pi / 3) + rng.normal(0, 1e-3, len(t)),
        "Signal_3": amp * np.cos(w * t + 2 * np.pi / 3) + rng.normal(0, 1e-3, len(t)),
    })


class TestCore(unittest.TestCase):
    def test_parse_value(self):
        for text, expected in [
            ("0.0034", 0.0034), ("3.4mH", 0.0034), ("500uH", 5e-4), ("0.5m", 5e-4),
            ("1.2 Ohm", 1.2), ("1.2 Ω", 1.2), ("0.05 om", 0.05), ("2H", 2.0),
        ]:
            self.assertAlmostEqual(parse_value(text), expected)
        self.assertIsNone(parse_value(None))

    def test_resolve_network(self):
        self.assertEqual(resolve_network("duzy_load")[0], "with_load_local")
        self.assertEqual(resolve_network("baza")[0], "sieciowy_baza_v1")

    def test_extract_params(self):
        self.assertEqual(extract_params("data/res_Lg_1.00e-03_Rg_0.02.txt"), (1e-3, 0.02))
        self.assertEqual(extract_params("res_SCR_10.00_Lg_5.00e-04_Rg_0.15"), (5e-4, 0.15))

    def test_slice_window_orientations(self):
        t = np.linspace(0, 0.5, 501)
        vals = np.column_stack([np.sin(t), np.cos(t), np.sin(2 * t)])
        df1 = slice_window(t, vals, window=0.1)
        df2 = slice_window(t, vals.T, window=0.1)
        np.testing.assert_allclose(df1["Signal_2"].values, df2["Signal_2"].values)
        self.assertGreaterEqual(df1["Time"].iloc[0], 0.4 - 1e-9)

    def test_h5_round_trip(self):
        df = make_3ph()
        t, vals = df["Time"].values, df[["Signal_1", "Signal_2", "Signal_3"]].values
        with tempfile.TemporaryDirectory() as tmp:
            h5 = os.path.join(tmp, "sweep.h5")
            save_h5(h5, "r1", t, vals, {"Lg": 5e-4, "Rg": 0.05})
            save_h5(h5, "r2", t, vals, {"Lg": 1e-3, "Rg": 0.15})
            self.assertEqual(len(load_h5_runs(h5)), 2)
            sample, lg, rg = load_sample(h5, lg=9.5e-4, rg=0.14)
            self.assertAlmostEqual(lg, 1e-3)
            self.assertAlmostEqual(rg, 0.15)
            self.assertIn("Signal_3", sample.columns)

    def test_sweep_config_and_dedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = os.path.join(tmp, "cfg.txt")
            with open(cfg, "w", encoding="utf-8") as f:
                f.write("Lg_min=0\nLg_max=0.001\nLg_num=3\nSCR=5, 10\n")
            g = load_sweep_config(cfg)
            np.testing.assert_allclose(g["Lg"], [0.0, 0.0005, 0.001])
            np.testing.assert_allclose(g["SCR"], [5.0, 10.0])

        k = run_key(["SCR", "Lg", "Rg"], {"SCR": 10.0, "Lg": 5e-4, "Rg": 0.05})
        self.assertEqual(k, "res_SCR_10.00_Lg_5.00e-04_Rg_0.05")
        self.assertTrue(already_saved({"SCR": 10.0, "Lg": 5e-4, "Rg": 0.05}, "other", set(), [{"SCR": 10.0, "Lg": 5e-4, "Rg": 0.05}]))

    def test_park_var_and_metrics(self):
        t = np.linspace(0, 0.1, 1001)
        w = 2 * np.pi * 50
        dq = park_dq(pd.DataFrame({
            "Time": t, "Signal_1": 100 * np.cos(w * t),
            "Signal_2": 100 * np.cos(w * t - 2 * np.pi / 3),
            "Signal_3": 100 * np.cos(w * t + 2 * np.pi / 3),
        }))
        np.testing.assert_allclose(dq["Vd"], 100.0, atol=1e-10)
        np.testing.assert_allclose(dq["Vq"], 0.0, atol=1e-10)

        df = make_3ph()
        self.assertLessEqual(np.max(np.abs(resample_df(df, normalize=True)["Signal_1"])), 1.0 + 1e-9)
        self.assertEqual(var_features(df).shape, (1, 42))

        el, er, ez = impedance_error(0.002, 0.5, 0.001, 0.2)
        self.assertAlmostEqual(ez, np.hypot(0.3, OMEGA * 0.001))
        self.assertAlmostEqual(rmse_z(el, er), ez)
        m = eval_metrics(np.array([[1e-3, 0.1], [2e-3, 0.2]]), np.array([[1e-3, 0.1], [2e-3, 0.2]]))
        self.assertAlmostEqual(m["Z"]["RMSE"], 0.0)

    def test_md_table(self):
        md = md_table(pd.DataFrame([{"Model": "A", "RMSE_Z": 0.25}, {"Model": "B", "RMSE_Z": 0.05}]), [("RMSE_Z", "RMSE_Z", ".2f")])
        self.assertIn("| **B** | **0.05** |", md)


class TestOfflineEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ready = all(os.path.exists(p) for p in (
            "ml_models/var_benchmark_models.joblib",
            "data/sieciowy_baza_15kV_with_load_local_sweep.h5",
            "data/sieciowy_baza_15kV_without_load_local_sweep.h5",
        ))

    def test_scripts_offline(self):
        if not self.ready:
            self.skipTest("Local HDF5/joblib artifacts not present.")
        from eval_10_points import run_evaluation
        from predict_impedance import predict
        from run_live_scenarios import run_live_eval
        from run_scenarios import run_all

        res = predict("with_load_local", target_lg=5e-4, target_rg=0.06, simulate=False)
        self.assertEqual(len(res), 1)
        self.assertIsNotNone(res[0]["Err_Z_Ohm"])

        self.assertEqual(len(run_evaluation(n_points=3)), 3)

        with tempfile.TemporaryDirectory() as tmp:
            live_xlsx = os.path.join(tmp, "live.xlsx")
            self.assertEqual(len(run_live_eval(use_live_plecs=False, excel_path=live_xlsx)), 8)
            self.assertTrue(os.path.exists(live_xlsx))

            scen_xlsx = os.path.join(tmp, "scen.xlsx")
            self.assertEqual(len(run_all(use_dataset=True, excel_path=scen_xlsx)), 20)
            with pd.ExcelFile(scen_xlsx) as xls:
                self.assertEqual(len(pd.read_excel(xls, "Z_Load_Local")), 10)
                self.assertEqual(len(pd.read_excel(xls, "Bez_Load_Local")), 10)
                self.assertFalse(pd.read_excel(xls, "Metryki_RMSE").isna().any().any())


if __name__ == "__main__":
    unittest.main()
