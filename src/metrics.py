"""Impedance error and regression evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.config import GRID_FREQ_HZ, TARGET_COLUMNS


@dataclass(frozen=True)
class ImpedanceError:
    """Absolute errors for Lg [H], Rg [Ohm], and complex impedance modulus |dZ| [Ohm]."""

    err_lg: float
    err_rg: float
    err_z: float


def compute_rmse_z(rmse_lg: float, rmse_rg: float, freq: float = GRID_FREQ_HZ) -> float:
    """Computes complex impedance RMSE modulus: sqrt(RMSE_Rg^2 + (2*pi*f * RMSE_Lg)^2)."""
    omega = 2.0 * np.pi * freq
    return float(np.sqrt(rmse_rg**2 + (omega * rmse_lg) ** 2))


def compute_impedance_error(
    lg_true: float,
    rg_true: float,
    lg_pred: float,
    rg_pred: float,
    freq: float = GRID_FREQ_HZ,
) -> ImpedanceError:
    """Computes point-wise absolute errors for Lg, Rg, and complex impedance |dZ|."""
    err_lg = abs(float(lg_true) - float(lg_pred))
    err_rg = abs(float(rg_true) - float(rg_pred))
    err_z = compute_rmse_z(err_lg, err_rg, freq=freq)
    return ImpedanceError(err_lg=err_lg, err_rg=err_rg, err_z=err_z)


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_cols: Sequence[str] = TARGET_COLUMNS,
    freq: float = GRID_FREQ_HZ,
) -> dict[str, dict[str, float]]:
    """Computes RMSE, MAE, and relative MAE percentages for each target column."""
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_pred_arr = np.asarray(y_pred, dtype=np.float64)
    if y_true_arr.ndim == 1:
        y_true_arr = y_true_arr.reshape(-1, 1)
    if y_pred_arr.ndim == 1:
        y_pred_arr = y_pred_arr.reshape(-1, 1)

    metrics: dict[str, dict[str, float]] = {}
    for i, name in enumerate(target_cols):
        yt = y_true_arr[:, i]
        yp = y_pred_arr[:, i]
        rmse = float(np.sqrt(mean_squared_error(yt, yp)))
        mae = float(mean_absolute_error(yt, yp))
        mean_true = float(np.mean(np.abs(yt)))
        range_true = float(np.ptp(yt))
        metrics[name] = {
            "RMSE": rmse,
            "MAE": mae,
            "MAE_PCT_MEAN": (mae / mean_true * 100.0) if mean_true > 0 else 0.0,
            "MAE_PCT_RANGE": (mae / range_true * 100.0) if range_true > 0 else 0.0,
        }

    if "Lg" in metrics and "Rg" in metrics:
        metrics["Z"] = {
            "RMSE": compute_rmse_z(metrics["Lg"]["RMSE"], metrics["Rg"]["RMSE"], freq=freq)
        }

    return metrics
