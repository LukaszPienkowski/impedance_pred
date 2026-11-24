"""File, parameter config, and HDF5 I/O helpers for PLECS simulation data."""

from __future__ import annotations

import csv
import os
import re
from typing import Any

import h5py
import numpy as np
import pandas as pd

from src.config import DEFAULT_H5_WINDOW_SEC, DEFAULT_WINDOW_SEC


def load_params_from_file(param_file_path: str) -> dict[str, Any]:
    """Reads simulation parameters from a key=value text file."""
    params: dict[str, Any] = {}
    try:
        with open(param_file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = (part.strip() for part in line.split("=", 1))
                try:
                    params[key] = float(value)
                except ValueError:
                    params[key] = value
        print(f"Loaded parameters from {os.path.basename(param_file_path)}: {params}")
    except Exception as exc:
        print(f"Warning: Could not read parameter file: {exc}")
    return params


def load_sweep_config_from_file(config_file_path: str) -> dict[str, np.ndarray] | None:
    """Reads parameter sweep grids from a text file.

    Supports both min/max/num definitions (e.g. Lg_min=0, Lg_max=0.001, Lg_num=10)
    and explicit comma-separated value lists (e.g. Lg=0, 1e-4, 2e-4, 5e-4).
    """
    if not os.path.isfile(config_file_path):
        return None

    raw_keys: dict[str, Any] = {}
    sweep_grids: dict[str, np.ndarray] = {}

    try:
        with open(config_file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val_str = (part.strip() for part in line.split("=", 1))
                if "," in val_str:
                    try:
                        vals = [float(v.strip()) for v in val_str.split(",") if v.strip()]
                        sweep_grids[key] = np.array(vals, dtype=np.float64)
                    except ValueError:
                        pass
                else:
                    try:
                        raw_keys[key] = float(val_str)
                    except ValueError:
                        raw_keys[key] = val_str

        param_bases = {
            k.rsplit("_", 1)[0]
            for k in raw_keys
            if k.endswith(("_min", "_max", "_num"))
        }
        for base in sorted(param_bases):
            min_k, max_k, num_k = f"{base}_min", f"{base}_max", f"{base}_num"
            if min_k in raw_keys and max_k in raw_keys:
                v_min = float(raw_keys[min_k])
                v_max = float(raw_keys[max_k])
                v_num = int(raw_keys.get(num_k, 10))
                sweep_grids[base] = np.linspace(v_min, v_max, v_num)

        if sweep_grids:
            print(f"Loaded sweep config from {os.path.basename(config_file_path)}: {list(sweep_grids.keys())}")
        return sweep_grids
    except Exception as exc:
        print(f"Warning: Could not read sweep config file: {exc}")
        return None


def extract_params(filepath: str) -> tuple[float | None, float | None]:
    """Extracts Lg and Rg values from filenames like 'res_Lg_1.00e-03_Rg_0.02.txt'."""
    filename = os.path.basename(filepath)
    num_pat = r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
    match = re.search(rf"Lg_({num_pat})_Rg_({num_pat})", filename)
    if match:
        try:
            return float(match.group(1)), float(match.group(2))
        except ValueError:
            pass
    return None, None


def slice_steady_state_dataframe(
    time_vec: np.ndarray,
    values_mat: Any,
    window_sec: float | None = DEFAULT_WINDOW_SEC,
    max_signals: int | None = None,
) -> pd.DataFrame:
    """Slices the final `window_sec` segment of time/values arrays into a DataFrame.

    Supports both HDF5 datasets (disk-level slicing) and in-memory NumPy arrays,
    handling 1D and 2D layouts in either (T, C) or (C, T) orientation.
    """
    time_arr = np.asarray(time_vec, dtype=np.float64)
    total_pts = len(time_arr)
    if total_pts == 0:
        raise ValueError("Empty time vector in simulation data.")

    if window_sec is not None:
        t_end = time_arr[-1]
        idx_start = int(np.searchsorted(time_arr, max(time_arr[0], t_end - window_sec)))
    else:
        idx_start = 0

    time_sub = time_arr[idx_start:]
    data_dict: dict[str, np.ndarray] = {"Time": time_sub}

    ndim = values_mat.ndim
    if ndim == 1:
        data_dict["Signal_1"] = np.asarray(values_mat[idx_start:], dtype=np.float64)
    elif ndim == 2:
        if values_mat.shape[0] == total_pts:
            vals_sub = np.asarray(values_mat[idx_start:, :], dtype=np.float64)
            n_sigs = vals_sub.shape[1] if max_signals is None else min(max_signals, vals_sub.shape[1])
            for j in range(n_sigs):
                data_dict[f"Signal_{j + 1}"] = vals_sub[:, j]
        else:
            vals_sub = np.asarray(values_mat[:, idx_start:], dtype=np.float64)
            n_sigs = vals_sub.shape[0] if max_signals is None else min(max_signals, vals_sub.shape[0])
            for j in range(n_sigs):
                data_dict[f"Signal_{j + 1}"] = vals_sub[j, :]
    else:
        raise ValueError(f"Unsupported values dimensionality: {ndim}")

    return pd.DataFrame(data_dict)


def load_h5_group_dataframe(
    grp: h5py.Group,
    window_sec: float | None = DEFAULT_WINDOW_SEC,
    max_signals: int | None = None,
) -> pd.DataFrame:
    """Loads a single HDF5 simulation run group as a steady-state DataFrame."""
    time_vec = grp["Time"][:]
    return slice_steady_state_dataframe(
        time_vec,
        grp["Values"],
        window_sec=window_sec,
        max_signals=max_signals,
    )


def save_results(output_folder: str, filename: str, time: Any, values: Any) -> str:
    """Saves simulation time and signal vectors to a tab-separated text file."""
    output_folder_abs = os.path.abspath(output_folder)
    os.makedirs(output_folder_abs, exist_ok=True)
    full_path = os.path.join(output_folder_abs, filename)

    try:
        is_multidim = (
            len(values) > 0
            and hasattr(values[0], "__len__")
            and not isinstance(values[0], (str, bytes))
        )
        n_signals = len(values) if is_multidim else 1
        with open(full_path, mode="w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file, delimiter="\t")
            writer.writerow(["Time"] + [f"Signal_{i + 1}" for i in range(n_signals)])
            for i in range(len(time)):
                if is_multidim:
                    row = [time[i]] + [values[j][i] for j in range(n_signals)]
                else:
                    row = [time[i], values[i]]
                writer.writerow(row)

        print(f"[OK] Results saved to: {full_path}")
    except Exception as exc:
        print(f"[ERROR] Saving file failed: {exc}")
    return full_path


def save_run_to_h5(
    h5_path: str,
    run_name: str,
    time_vector: Any,
    values_matrix: Any,
    params_dict: dict[str, Any] | None = None,
) -> None:
    """Saves or overwrites a simulation run inside an HDF5 file with gzip compression."""
    h5_dir = os.path.dirname(os.path.abspath(h5_path))
    if h5_dir:
        os.makedirs(h5_dir, exist_ok=True)

    with h5py.File(h5_path, "a") as h5f:
        runs_group = h5f.require_group("runs")
        if run_name in runs_group:
            del runs_group[run_name]

        grp = runs_group.create_group(run_name)
        time_arr = np.asarray(time_vector, dtype=np.float64)
        val_arr = np.asarray(values_matrix, dtype=np.float64)

        grp.create_dataset("Time", data=time_arr, compression="gzip", compression_opts=4)
        grp.create_dataset("Values", data=val_arr, compression="gzip", compression_opts=4)

        if params_dict:
            for k, v in params_dict.items():
                if v is not None:
                    grp.attrs[k] = v

    print(f"[OK] Saved {run_name} to HDF5: {h5_path}")


def load_sweep_from_h5(
    h5_path: str,
    window_sec: float = DEFAULT_H5_WINDOW_SEC,
) -> list[pd.DataFrame]:
    """Loads all simulation runs from an HDF5 sweep file as steady-state DataFrames."""
    if not os.path.exists(h5_path):
        raise FileNotFoundError(f"HDF5 file not found: {h5_path}")

    all_sims: list[pd.DataFrame] = []
    with h5py.File(h5_path, "r") as h5f:
        runs_group = h5f["runs"] if "runs" in h5f else h5f
        for run_name in runs_group.keys():
            grp = runs_group[run_name]
            if len(grp["Time"]) == 0:
                continue
            df = load_h5_group_dataframe(grp, window_sec=window_sec)
            for k in grp.attrs.keys():
                df[k] = grp.attrs[k]
            all_sims.append(df)

    return all_sims


def load_simulation_sample(
    file_path: str,
    target_lg: float | None = None,
    target_rg: float | None = None,
    sample_idx: int | None = None,
    window_sec: float = DEFAULT_WINDOW_SEC,
    verbose: bool = True,
) -> tuple[pd.DataFrame, float | None, float | None]:
    """Loads a single simulation sample from .h5, .csv, or .txt.

    For HDF5 sweeps, selects the closest (Lg, Rg) match when targets are given,
    or selects by `sample_idx` otherwise.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Simulation file not found: {file_path}")

    if file_path.endswith(".h5"):
        with h5py.File(file_path, "r") as h5f:
            runs_group = h5f["runs"] if "runs" in h5f else h5f
            keys = list(runs_group.keys())
            if not keys:
                raise ValueError(f"No simulations found in HDF5: {file_path}")

            chosen_key: str | None = None
            if target_lg is not None or target_rg is not None:
                min_dist = float("inf")
                for k in keys:
                    attrs = runs_group[k].attrs
                    lg_val = attrs.get("Lg")
                    rg_val = attrs.get("Rg")
                    if lg_val is None or rg_val is None:
                        continue
                    dist = 0.0
                    if target_lg is not None:
                        dist += ((float(lg_val) - target_lg) / 1e-3) ** 2
                    if target_rg is not None:
                        dist += ((float(rg_val) - target_rg) / 0.1) ** 2
                    if dist < min_dist:
                        min_dist = dist
                        chosen_key = k

                if chosen_key and verbose:
                    m_attrs = runs_group[chosen_key].attrs
                    lg_m = float(m_attrs.get("Lg"))
                    rg_m = float(m_attrs.get("Rg"))
                    print(f"-> Selected sweep run by (Lg, Rg): '{chosen_key}'")
                    print(
                        f"   Requested : Lg = {target_lg if target_lg is not None else 'any'}, "
                        f"Rg = {target_rg if target_rg is not None else 'any'}"
                    )
                    print(
                        f"   Matched   : Lg = {lg_m:.6e} H ({lg_m * 1e3:.4f} mH), "
                        f"Rg = {rg_m:.4f} Ohm\n"
                    )

            if not chosen_key:
                idx = max(0, min(sample_idx if sample_idx is not None else 0, len(keys) - 1))
                chosen_key = keys[idx]
                if verbose:
                    print(f"-> Selected sweep run by sample index [{idx}]: '{chosen_key}'\n")

            grp = runs_group[chosen_key]
            df = load_h5_group_dataframe(grp, window_sec=window_sec)
            lg_true = grp.attrs.get("Lg")
            rg_true = grp.attrs.get("Rg")
            return (
                df,
                float(lg_true) if lg_true is not None else None,
                float(rg_true) if rg_true is not None else None,
            )

    sep = "\t" if file_path.endswith(".txt") else ","
    df_raw = pd.read_csv(file_path, sep=sep)
    lg_true, rg_true = extract_params(file_path)
    return df_raw, lg_true, rg_true
