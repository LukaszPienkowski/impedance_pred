"""Unit and offline integration tests for the refactored plecs_wrapper codebase."""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from benchmark_all_var_models import render_markdown_table
from run_sweep import build_run_identity, is_already_saved
from src import utils
from src.config import GRID_OMEGA, parse_param_value, resolve_plecs_model
from src.features import extract_var_features, park_transformation, resample_signals
from src.io_utils import (
    extract_params,
    load_simulation_sample,
    load_sweep_config_from_file,
    load_sweep_from_h5,
    save_run_to_h5,
    slice_steady_state_dataframe,
)
from src.metrics import compute_impedance_error, compute_regression_metrics, compute_rmse_z


def _make_three_phase_df(duration: float = 0.2, fs: int = 10_000, amp: float = 325.0) -> pd.DataFrame:
    t = np.arange(0.0, duration, 1.0 / fs)
    w = 2.0 * np.pi * 50.0
    rng = np.random.default_rng(123)
    noise = lambda: rng.normal(0.0, 1e-3, size=len(t))
    return pd.DataFrame(
        {
            "Time": t,
            "Signal_1": amp * np.cos(w * t) + noise(),
            "Signal_2": amp * np.cos(w * t - 2.0 * np.pi / 3.0) + noise(),
            "Signal_3": amp * np.cos(w * t + 2.0 * np.pi / 3.0) + noise(),
        }
    )


class TestConfigAndParsers(unittest.TestCase):
    def test_parse_param_value_units(self) -> None:
        self.assertAlmostEqual(parse_param_value("0.0034"), 0.0034)
        self.assertAlmostEqual(parse_param_value("3.4mH"), 0.0034)
        self.assertAlmostEqual(parse_param_value("500uH"), 5e-4)
        self.assertAlmostEqual(parse_param_value("0.5m"), 5e-4)
        self.assertAlmostEqual(parse_param_value("1.2 Ohm"), 1.2)
        self.assertAlmostEqual(parse_param_value("1.2 Ω"), 1.2)
        self.assertAlmostEqual(parse_param_value("0.05 om"), 0.05)
        self.assertAlmostEqual(parse_param_value("2H"), 2.0)
        self.assertIsNone(parse_param_value(None))

    def test_resolve_plecs_model_aliases(self) -> None:
        key, info = resolve_plecs_model("duzy_load")
        self.assertEqual(key, "with_load_local")
        self.assertIsNotNone(info)
        self.assertTrue(info["plecs"].endswith("sieciowy_baza_15kV_with_load_local.plecs"))

        key2, info2 = resolve_plecs_model("baza")
        self.assertEqual(key2, "sieciowy_baza_v1")
        self.assertIsNotNone(info2)


class TestIOUtils(unittest.TestCase):
    def test_extract_params_from_filename(self) -> None:
        lg, rg = extract_params("data/res_Lg_1.00e-03_Rg_0.02.txt")
        self.assertAlmostEqual(lg, 1e-3)
        self.assertAlmostEqual(rg, 0.02)

        lg2, rg2 = extract_params("res_SCR_10.00_Lg_5.00e-04_Rg_0.15")
        self.assertAlmostEqual(lg2, 5e-4)
        self.assertAlmostEqual(rg2, 0.15)

    def test_slice_steady_state_both_orientations(self) -> None:
        t = np.linspace(0.0, 0.5, 501)
        vals_tc = np.column_stack([np.sin(t), np.cos(t), np.sin(2 * t)])
        vals_ct = vals_tc.T

        df_tc = slice_steady_state_dataframe(t, vals_tc, window_sec=0.1)
        df_ct = slice_steady_state_dataframe(t, vals_ct, window_sec=0.1)

        self.assertEqual(list(df_tc.columns), ["Time", "Signal_1", "Signal_2", "Signal_3"])
        self.assertEqual(len(df_tc), len(df_ct))
        np.testing.assert_allclose(df_tc["Signal_2"].values, df_ct["Signal_2"].values)
        self.assertGreaterEqual(df_tc["Time"].iloc[0], 0.4 - 1e-9)

    def test_h5_round_trip_and_sample_lookup(self) -> None:
        df_sim = _make_three_phase_df()
        t = df_sim["Time"].values
        vals = df_sim[["Signal_1", "Signal_2", "Signal_3"]].values

        with tempfile.TemporaryDirectory() as tmpdir:
            h5_path = os.path.join(tmpdir, "test_sweep.h5")
            save_run_to_h5(h5_path, "run_a", t, vals, params_dict={"Lg": 0.0005, "Rg": 0.05})
            save_run_to_h5(h5_path, "run_b", t, vals, params_dict={"Lg": 0.0010, "Rg": 0.15})

            loaded = load_sweep_from_h5(h5_path, window_sec=0.15)
            self.assertEqual(len(loaded), 2)

            df_match, lg, rg = load_simulation_sample(
                h5_path, target_lg=0.00095, target_rg=0.14, verbose=False
            )
            self.assertAlmostEqual(lg, 0.0010)
            self.assertAlmostEqual(rg, 0.15)
            self.assertIn("Signal_3", df_match.columns)

    def test_load_sweep_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = os.path.join(tmpdir, "sweep.txt")
            with open(cfg, "w", encoding="utf-8") as f:
                f.write("# comment\nLg_min=0\nLg_max=0.001\nLg_num=3\nSCR=5, 10, 20\n")
            grids = load_sweep_config_from_file(cfg)
            self.assertIsNotNone(grids)
            np.testing.assert_allclose(grids["Lg"], [0.0, 0.0005, 0.001])
            np.testing.assert_allclose(grids["SCR"], [5.0, 10.0, 20.0])


class TestFeaturesAndMetrics(unittest.TestCase):
    def test_park_transformation_balanced_cosine(self) -> None:
        t = np.linspace(0.0, 0.1, 1001)
        w = 2.0 * np.pi * 50.0
        amp = 100.0
        df = pd.DataFrame(
            {
                "Time": t,
                "Signal_1": amp * np.cos(w * t),
                "Signal_2": amp * np.cos(w * t - 2.0 * np.pi / 3.0),
                "Signal_3": amp * np.cos(w * t + 2.0 * np.pi / 3.0),
            }
        )
        dq = park_transformation(df, freq=50.0)
        np.testing.assert_allclose(dq["Vd"].values, amp, atol=1e-10)
        np.testing.assert_allclose(dq["Vq"].values, 0.0, atol=1e-10)

    def test_resample_and_var_feature_shape(self) -> None:
        df = _make_three_phase_df()
        df_norm = resample_signals(df, fs=10_000, normalize=True)
        self.assertLessEqual(float(np.max(np.abs(df_norm["Signal_1"]))), 1.0 + 1e-9)

        feats = extract_var_features(df, max_p=10, fs=10_000)
        # VAR(10) on 2 series -> (1 intercept + 10*2 lags) * 2 equations = 42 features
        self.assertEqual(feats.shape, (1, 42))

    def test_impedance_error_and_regression_metrics(self) -> None:
        err = compute_impedance_error(0.002, 0.5, 0.001, 0.2)
        self.assertAlmostEqual(err.err_lg, 0.001)
        self.assertAlmostEqual(err.err_rg, 0.3)
        self.assertAlmostEqual(err.err_z, np.sqrt(0.3**2 + (GRID_OMEGA * 0.001) ** 2))
        self.assertAlmostEqual(compute_rmse_z(0.001, 0.3), err.err_z)

        y_true = np.array([[0.001, 0.1], [0.002, 0.2]])
        y_pred = np.array([[0.001, 0.1], [0.002, 0.2]])
        m = compute_regression_metrics(y_true, y_pred)
        self.assertAlmostEqual(m["Lg"]["RMSE"], 0.0)
        self.assertAlmostEqual(m["Z"]["RMSE"], 0.0)


class TestHelpersAndFacade(unittest.TestCase):
    def test_utils_facade_exports(self) -> None:
        for attr in (
            "ensure_plecs_running",
            "park_transformation",
            "load_and_resample",
            "evaluate_and_save_model",
            "evaluate_pretrained_model",
            "save_run_to_h5",
            "load_sweep_from_h5",
        ):
            self.assertTrue(hasattr(utils, attr), f"Missing export src.utils.{attr}")

    def test_sweep_run_identity_and_dedup(self) -> None:
        desc, rname = build_run_identity(["SCR", "Lg", "Rg"], {"SCR": 10.0, "Lg": 0.0005, "Rg": 0.05})
        self.assertEqual(rname, "res_SCR_10.00_Lg_5.00e-04_Rg_0.05")
        self.assertIn("Lg=5.00e-04", desc)
        self.assertTrue(
            is_already_saved(
                {"SCR": 10.0, "Lg": 0.0005, "Rg": 0.05},
                "other_name",
                set(),
                [{"SCR": 10.0, "Lg": 0.0005, "Rg": 0.05}],
            )
        )

    def test_markdown_table_highlights_minimum(self) -> None:
        df = pd.DataFrame(
            [
                {"Model": "A", "RMSE_Z": 0.25},
                {"Model": "B", "RMSE_Z": 0.05},
            ]
        )
        md = render_markdown_table(df, [("RMSE_Z", "RMSE_Z", ".2f")])
        self.assertIn("| **A** | 0.25 |", md)
        self.assertIn("| **B** | **0.05** |", md)


class TestOfflineEndToEnd(unittest.TestCase):
    """Runs offline integration checks if local datasets and models are present."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.has_local_artifacts = all(
            os.path.exists(p)
            for p in (
                "ml_models/var_benchmark_models.joblib",
                "data/sieciowy_baza_15kV_with_load_local_sweep.h5",
                "data/sieciowy_baza_15kV_without_load_local_sweep.h5",
            )
        )

    def test_predict_from_dataset(self) -> None:
        if not self.has_local_artifacts:
            self.skipTest("Local HDF5/joblib artifacts not present.")
        from predict_impedance import predict

        res = predict(
            target_network="with_load_local",
            trained_on="sieciowy_baza_v1",
            ml_model_name="best",
            target_lg=0.0005,
            target_rg=0.06,
            simulate=False,
        )
        self.assertEqual(len(res), 1)
        self.assertIsNotNone(res[0]["Err_Z_Ohm"])

    def test_eval_10_points_subset(self) -> None:
        if not self.has_local_artifacts:
            self.skipTest("Local HDF5/joblib artifacts not present.")
        from eval_10_points import run_evaluation

        df_res = run_evaluation(n_points=3)
        self.assertEqual(len(df_res), 3)
        self.assertFalse(df_res["NoLoad_Err_Z_Ohm"].isna().any())
        self.assertFalse(df_res["WithLoad_Err_Z_Ohm"].isna().any())

    def test_run_live_scenarios_offline_excel(self) -> None:
        if not self.has_local_artifacts:
            self.skipTest("Local HDF5/joblib artifacts not present.")
        from run_live_scenarios import run_live_eval

        with tempfile.TemporaryDirectory() as tmpdir:
            out_xlsx = os.path.join(tmpdir, "live_test.xlsx")
            df_out = run_live_eval(use_live_plecs=False, excel_path=out_xlsx)
            self.assertEqual(len(df_out), 8)
            self.assertTrue(os.path.exists(out_xlsx))

    def test_run_scenarios_excel_sheets_populated(self) -> None:
        if not self.has_local_artifacts:
            self.skipTest("Local HDF5/joblib artifacts not present.")
        from run_scenarios import run_all

        with tempfile.TemporaryDirectory() as tmpdir:
            out_xlsx = os.path.join(tmpdir, "scenarios_test.xlsx")
            df_out = run_all(use_dataset=True, excel_path=out_xlsx)
            self.assertEqual(len(df_out), 20)

            with pd.ExcelFile(out_xlsx) as xls:
                self.assertEqual(
                    set(xls.sheet_names),
                    {"Wszystkie_Scenariusze", "Z_Load_Local", "Bez_Load_Local", "Metryki_RMSE"},
                )
                self.assertEqual(len(pd.read_excel(xls, "Z_Load_Local")), 10)
                self.assertEqual(len(pd.read_excel(xls, "Bez_Load_Local")), 10)
                metrics_df = pd.read_excel(xls, "Metryki_RMSE")
                self.assertEqual(len(metrics_df), 2)
                self.assertFalse(metrics_df.isna().any().any())


if __name__ == "__main__":
    unittest.main()
