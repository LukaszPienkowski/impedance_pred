"""Signal processing, Park dq transformation, and VAR feature extraction."""

from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from statsmodels.tsa.api import VAR

from src.config import (
    DEFAULT_FS,
    DEFAULT_VAR_LAG,
    DEFAULT_WINDOW_SEC,
    GRID_FREQ_HZ,
    SIGNAL_COLUMNS,
)
from src.io_utils import extract_params, load_sweep_from_h5


def park_transformation(df: pd.DataFrame, freq: float = GRID_FREQ_HZ) -> pd.DataFrame:
    """Applies Park (dq0) transformation to 3-phase signals Signal_1, Signal_2, Signal_3."""
    t = df["Time"].to_numpy(dtype=np.float64)
    theta = 2.0 * np.pi * freq * t
    v_a = df["Signal_1"].to_numpy(dtype=np.float64)
    v_b = df["Signal_2"].to_numpy(dtype=np.float64)
    v_c = df["Signal_3"].to_numpy(dtype=np.float64)

    shift = 2.0 * np.pi / 3.0
    vd = (2.0 / 3.0) * (v_a * np.cos(theta) + v_b * np.cos(theta - shift) + v_c * np.cos(theta + shift))
    vq = -(2.0 / 3.0) * (v_a * np.sin(theta) + v_b * np.sin(theta - shift) + v_c * np.sin(theta + shift))
    return pd.DataFrame({"Vd": vd, "Vq": vq})


def resample_signals(
    df_raw: pd.DataFrame,
    fs: int = DEFAULT_FS,
    window_sec: float = DEFAULT_WINDOW_SEC,
    normalize: bool = False,
    noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Resamples 3-phase signals onto a uniform grid over the final `window_sec`."""
    t_raw = df_raw["Time"].to_numpy(dtype=np.float64)
    t_min, t_max = float(t_raw[0]), float(t_raw[-1])
    window = min(window_sec, t_max - t_min)
    t_start = max(t_min, t_max - window)
    t_new = np.arange(t_start, t_max, 1.0 / fs)

    resampled: dict[str, np.ndarray] = {"Time": t_new}
    for col in SIGNAL_COLUMNS:
        if col not in df_raw.columns:
            raise KeyError(
                f"Column '{col}' not found in simulation dataframe. Available: {list(df_raw.columns)}"
            )
        f_interp = interp1d(t_raw, df_raw[col].to_numpy(dtype=np.float64), kind="linear", fill_value="extrapolate")
        sig = f_interp(t_new)
        if normalize:
            v_base = float(np.max(np.abs(sig)))
            if v_base > 1e-6:
                sig = sig / v_base
        if noise_std > 0.0:
            noise = (
                rng.normal(0.0, noise_std, size=len(t_new))
                if rng is not None
                else np.random.normal(0.0, noise_std, size=len(t_new))
            )
            sig = sig + noise
        resampled[col] = sig

    return pd.DataFrame(resampled)


def extract_var_features_from_dq(df_dq: pd.DataFrame, max_p: int = DEFAULT_VAR_LAG) -> np.ndarray:
    """Fits a VAR(max_p) model to (Vd, Vq) and returns the flattened coefficient vector."""
    return VAR(df_dq[["Vd", "Vq"]]).fit(max_p).params.values.flatten()


def extract_var_features(
    df_raw: pd.DataFrame,
    max_p: int = DEFAULT_VAR_LAG,
    fs: int = DEFAULT_FS,
    window_sec: float = DEFAULT_WINDOW_SEC,
    normalize: bool = False,
) -> np.ndarray:
    """Resamples raw 3-phase signals, applies Park dq transform, and extracts VAR(max_p) features.

    Returns a 2D array of shape (1, n_features) ready for scikit-learn scalers/regressors.
    """
    df_res = resample_signals(df_raw, fs=fs, window_sec=window_sec, normalize=normalize)
    df_dq = park_transformation(df_res)
    return extract_var_features_from_dq(df_dq, max_p=max_p).reshape(1, -1)


def extract_var_feature_matrix(sims: list[pd.DataFrame], max_p: int = DEFAULT_VAR_LAG) -> np.ndarray:
    """Extracts a 2D feature matrix (N, n_features) from a list of Park-transformed DataFrames."""
    return np.array([extract_var_features_from_dq(df, max_p=max_p) for df in sims])


def load_and_resample(
    data_source: str = "data/sweep_results.h5",
    fs: int = DEFAULT_FS,
    noise_std: float = 1e-6,
    seed: int | None = None,
) -> list[pd.DataFrame]:
    """Loads simulation runs from HDF5 or TXT directory, resamples at `fs`, and applies Park dq."""
    raw_sims: list[pd.DataFrame] = []

    if os.path.isfile(data_source) and data_source.endswith(".h5"):
        print(f"Loading simulation sweep from HDF5 file: {data_source}...")
        raw_sims = load_sweep_from_h5(data_source)
    elif os.path.exists("data/sweep_results.h5") and not os.path.isdir(data_source):
        print("Loading simulation sweep from default HDF5 file: data/sweep_results.h5...")
        raw_sims = load_sweep_from_h5("data/sweep_results.h5")
    elif os.path.isdir(data_source):
        files = glob.glob(os.path.join(data_source, "res_Lg_*_Rg_*.txt"))
        if not files:
            files = glob.glob(os.path.join(data_source, "*", "res_Lg_*_Rg_*.txt"))
        if not files:
            return []
        print(f"Loading {len(files)} TXT files from {data_source}...")
        for filepath in files:
            lg, rg = extract_params(filepath)
            if lg is None:
                continue
            try:
                df_raw = pd.read_csv(filepath, sep="\t")
                df_raw["Lg"] = lg
                df_raw["Rg"] = rg
                raw_sims.append(df_raw)
            except Exception as exc:
                print(f"Error processing {filepath}: {exc}")

    if not raw_sims:
        print("No simulation data found.")
        return []

    print(f"Resampling {len(raw_sims)} simulations at fs={fs}Hz...")
    rng = np.random.default_rng(seed) if seed is not None else None
    all_sims: list[pd.DataFrame] = []
    reserved = {"Time", *SIGNAL_COLUMNS}

    for df_raw in raw_sims:
        try:
            param_cols = [c for c in df_raw.columns if c not in reserved]
            df_res = resample_signals(df_raw, fs=fs, window_sec=DEFAULT_WINDOW_SEC, noise_std=noise_std, rng=rng)
            df_dq = park_transformation(df_res)
            for pc in param_cols:
                df_dq[pc] = df_raw[pc].iloc[0]
            all_sims.append(df_dq)
        except Exception as exc:
            print(f"Error during resampling: {exc}")

    return all_sims
