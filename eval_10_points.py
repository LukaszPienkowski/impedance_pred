"""Evaluate a trained ML model on N representative common points across 15kV HDF5 sweeps."""

from __future__ import annotations

import argparse
from typing import Any

import h5py
import numpy as np
import pandas as pd

from src.config import AVAILABLE_PLECS_MODELS, DEFAULT_FS, DEFAULT_VAR_LAG
from src.features import extract_var_features
from src.io_utils import load_h5_group_dataframe
from src.metrics import ImpedanceError, compute_impedance_error
from src.models import load_ml_models_dict, predict_impedance_values


def select_common_points(
    file_without: str,
    file_with: str,
    *,
    target_scr: float = 10.0,
    n_points: int = 10,
) -> pd.DataFrame:
    """Finds common (Lg, Rg) runs across both HDF5 sweeps and selects `n_points` evenly."""
    with h5py.File(file_without, "r") as f_no, h5py.File(file_with, "r") as f_with:
        r_no = f_no["runs"] if "runs" in f_no else f_no
        r_with = f_with["runs"] if "runs" in f_with else f_with

        common = [
            {
                "key": k,
                "Lg": float(r_no[k].attrs["Lg"]),
                "Rg": float(r_no[k].attrs["Rg"]),
                "SCR": float(r_no[k].attrs.get("SCR", target_scr)),
            }
            for k in r_no.keys()
            if k in r_with
        ]

    df_common = pd.DataFrame(common)
    df_scr = (
        df_common[np.isclose(df_common["SCR"], target_scr)]
        .sort_values(by=["Lg", "Rg"])
        .reset_index(drop=True)
    )
    if df_scr.empty:
        raise ValueError(f"No common points found with SCR={target_scr}.")

    count = min(n_points, len(df_scr))
    indices = np.linspace(0, len(df_scr) - 1, count, dtype=int)
    return df_scr.iloc[indices].copy().reset_index(drop=True)


def _evaluate_group(
    grp: h5py.Group,
    lg_true: float,
    rg_true: float,
    model: Any,
    scaler: Any,
) -> tuple[float, float, ImpedanceError]:
    df_raw = load_h5_group_dataframe(grp, window_sec=0.1, max_signals=3)
    features = extract_var_features(df_raw, max_p=DEFAULT_VAR_LAG, fs=DEFAULT_FS)
    lg_pred, rg_pred = predict_impedance_values(features, model, scaler)
    err = compute_impedance_error(lg_true, rg_true, lg_pred, rg_pred)
    return lg_pred, rg_pred, err


def run_evaluation(
    ml_model: str = "best",
    trained_on: str = "sieciowy_baza_v1",
    n_points: int = 10,
    target_scr: float = 10.0,
) -> pd.DataFrame:
    """Runs the 10-point side-by-side comparison between 15kV without-load and with-load sweeps."""
    models_dict, resolved_net = load_ml_models_dict(ml_model, trained_on=trained_on)
    model_name, (model, scaler) = next(iter(models_dict.items()))
    print(f"Loaded Model: {model_name} trained on {resolved_net}")

    file_without = AVAILABLE_PLECS_MODELS["without_load_local"]["data"]
    file_with = AVAILABLE_PLECS_MODELS["with_load_local"]["data"]
    selected_points = select_common_points(
        file_without, file_with, target_scr=target_scr, n_points=n_points
    )

    results: list[dict[str, Any]] = []
    with h5py.File(file_without, "r") as f_no, h5py.File(file_with, "r") as f_with:
        r_no = f_no["runs"] if "runs" in f_no else f_no
        r_with = f_with["runs"] if "runs" in f_with else f_with

        for idx, row in selected_points.iterrows():
            key = row["key"]
            lg_true = float(row["Lg"])
            rg_true = float(row["Rg"])

            lg_no, rg_no, err_no = _evaluate_group(r_no[key], lg_true, rg_true, model, scaler)
            lg_with, rg_with, err_with = _evaluate_group(r_with[key], lg_true, rg_true, model, scaler)

            results.append(
                {
                    "Nr": int(idx) + 1,
                    "Lg_true_mH": lg_true * 1e3,
                    "Rg_true_Ohm": rg_true,
                    "NoLoad_Lg_pred_mH": lg_no * 1e3,
                    "NoLoad_Rg_pred_Ohm": rg_no,
                    "NoLoad_Err_Lg_mH": err_no.err_lg * 1e3,
                    "NoLoad_Err_Rg_Ohm": err_no.err_rg,
                    "NoLoad_Err_Z_Ohm": err_no.err_z,
                    "WithLoad_Lg_pred_mH": lg_with * 1e3,
                    "WithLoad_Rg_pred_Ohm": rg_with,
                    "WithLoad_Err_Lg_mH": err_with.err_lg * 1e3,
                    "WithLoad_Err_Rg_Ohm": err_with.err_rg,
                    "WithLoad_Err_Z_Ohm": err_with.err_z,
                }
            )

    df_res = pd.DataFrame(results)
    print("\n" + "=" * 80)
    print(f"EVALUATION RESULTS: {len(df_res)} POINTS COMPARISON (15kV Without Load vs 15kV With Load)")
    print("=" * 80)
    print(df_res.to_string(index=False))

    rmse_lg_no = float(np.sqrt(np.mean((df_res["NoLoad_Err_Lg_mH"] * 1e-3) ** 2)))
    rmse_rg_no = float(np.sqrt(np.mean(df_res["NoLoad_Err_Rg_Ohm"] ** 2)))
    rmse_z_no = float(np.sqrt(np.mean(df_res["NoLoad_Err_Z_Ohm"] ** 2)))

    rmse_lg_with = float(np.sqrt(np.mean((df_res["WithLoad_Err_Lg_mH"] * 1e-3) ** 2)))
    rmse_rg_with = float(np.sqrt(np.mean(df_res["WithLoad_Err_Rg_Ohm"] ** 2)))
    rmse_z_with = float(np.sqrt(np.mean(df_res["WithLoad_Err_Z_Ohm"] ** 2)))

    print("\nAGGREGATE METRICS:")
    print(
        f"Bez obciazenia (without_load): RMSE_Lg = {rmse_lg_no * 1e3:.4f} mH, "
        f"RMSE_Rg = {rmse_rg_no:.4f} Ohm, RMSE_Z = {rmse_z_no:.4f} Ohm"
    )
    print(
        f"Z obciazeniem  (with_load)   : RMSE_Lg = {rmse_lg_with * 1e3:.4f} mH, "
        f"RMSE_Rg = {rmse_rg_with:.4f} Ohm, RMSE_Z = {rmse_z_with:.4f} Ohm"
    )
    return df_res


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare ML impedance predictions on representative 15kV sweep points."
    )
    parser.add_argument("--ml-model", type=str, default="best", help="ML model selector (default: 'best')")
    parser.add_argument(
        "--trained-on",
        type=str,
        default="sieciowy_baza_v1",
        help="Training network for ML model (default: 'sieciowy_baza_v1')",
    )
    parser.add_argument("--n-points", type=int, default=10, help="Number of grid points to evaluate")
    parser.add_argument("--scr", type=float, default=10.0, help="SCR value to filter common points")
    args = parser.parse_args()

    run_evaluation(
        ml_model=args.ml_model,
        trained_on=args.trained_on,
        n_points=args.n_points,
        target_scr=args.scr,
    )


if __name__ == "__main__":
    main()
