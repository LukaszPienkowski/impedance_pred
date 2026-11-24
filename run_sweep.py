"""Grid parameter sweep runner for PLECS models with resumable HDF5 storage."""

from __future__ import annotations

import argparse
import contextlib
import itertools
import os
import sys
from typing import Any, Iterator

import h5py
import numpy as np

from src.config import DEFAULT_DATA_DIR, DEFAULT_MODELS_DIR, load_plecs_env, resolve_model_path
from src.io_utils import load_sweep_config_from_file, save_run_to_h5
from src.plecs_client import ensure_plecs_running, run_plecs_simulation

PREFERRED_PARAM_ORDER = ("SCR", "Lg", "Rg")
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


@contextlib.contextmanager
def prevent_system_sleep() -> Iterator[None]:
    """Prevents Windows idle sleep during long parameter sweeps."""
    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        except Exception:
            pass
    try:
        yield
    finally:
        if os.name == "nt":
            try:
                import ctypes

                ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
            except Exception:
                pass


def format_param_value(val: Any) -> str:
    """Formats a sweep parameter value consistently for run names and log output."""
    if isinstance(val, (float, int, np.floating, np.integer)):
        fval = float(val)
        if abs(fval) > 0 and (abs(fval) < 0.01 or abs(fval) >= 1000):
            return f"{fval:.2e}"
        if fval == round(fval, 2):
            return f"{fval:.2f}"
        return f"{fval}"
    return str(val)


def build_run_identity(
    param_names: list[str], curr_params: dict[str, Any]
) -> tuple[str, str]:
    """Builds a human-readable parameter summary and HDF5 run group key."""
    desc_parts = []
    name_parts = ["res"]
    for key in param_names:
        val_str = format_param_value(curr_params[key])
        desc_parts.append(f"{key}={val_str}")
        name_parts.append(f"{key}_{val_str}")
    return ", ".join(desc_parts), "_".join(name_parts)


def load_existing_runs(hdf5_file: str) -> tuple[set[str], list[dict[str, float]]]:
    """Loads existing run names and rounded parameter dictionaries from an HDF5 sweep."""
    existing_runs: set[str] = set()
    existing_param_sets: list[dict[str, float]] = []
    if not os.path.exists(hdf5_file):
        return existing_runs, existing_param_sets

    try:
        with h5py.File(hdf5_file, "r") as h5f:
            runs_group = h5f["runs"] if "runs" in h5f else h5f
            for rname in runs_group.keys():
                existing_runs.add(rname)
                grp = runs_group[rname]
                existing_param_sets.append(
                    {k: round(float(v), 8) for k, v in grp.attrs.items()}
                )
    except Exception as exc:
        print(f"Notice: Could not read existing runs: {exc}")

    return existing_runs, existing_param_sets


def is_already_saved(
    curr_params: dict[str, Any],
    run_name: str,
    existing_runs: set[str],
    existing_param_sets: list[dict[str, float]],
) -> bool:
    """Checks whether a parameter combination is already stored in the HDF5 sweep."""
    if run_name in existing_runs:
        return True
    curr_rounded = {k: round(float(v), 8) for k, v in curr_params.items()}
    return any(
        all(k in p_set and abs(p_set[k] - curr_rounded[k]) < 1e-7 for k in curr_rounded)
        for p_set in existing_param_sets
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run parameter sweep for a PLECS model.")
    parser.add_argument(
        "--model",
        type=str,
        default="sieciowy_baza_15kV_without_load_local",
        help="Model name (default: 'sieciowy_baza_15kV_without_load_local')",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Custom sweep parameter config file path",
    )
    parser.add_argument(
        "--num-lg",
        type=int,
        default=10,
        help="Fallback number of Lg sweep points if no config file",
    )
    parser.add_argument(
        "--num-rg",
        type=int,
        default=10,
        help="Fallback number of Rg sweep points if no config file",
    )
    parser.add_argument(
        "--force-rerun",
        action="store_true",
        help="Force re-simulating existing runs in HDF5 file",
    )
    args = parser.parse_args()

    model_path = resolve_model_path(args.model, DEFAULT_MODELS_DIR)
    if not model_path:
        print(f"Error: .plecs model file not found for: '{args.model}' in '{DEFAULT_MODELS_DIR}'")
        sys.exit(1)

    model_path_abs = os.path.abspath(model_path)
    model_name = os.path.splitext(os.path.basename(model_path))[0]
    hdf5_file = os.path.join(DEFAULT_DATA_DIR, f"{model_name}_sweep.h5")

    config_file = args.config or os.path.join(DEFAULT_MODELS_DIR, f"{model_name}_sweep_config.txt")
    sweep_config = load_sweep_config_from_file(config_file)
    if not sweep_config:
        print(
            f"Notice: Custom sweep config not found at '{config_file}', "
            "using fallback Lg and Rg grid ranges."
        )
        sweep_config = {
            "Lg": np.linspace(0.0, 1000e-6, args.num_lg),
            "Rg": np.linspace(0.0, 0.2, args.num_rg),
        }

    param_names = [p for p in PREFERRED_PARAM_ORDER if p in sweep_config] + [
        p for p in sweep_config if p not in PREFERRED_PARAM_ORDER
    ]
    combinations = list(itertools.product(*(sweep_config[k] for k in param_names)))
    total_points = len(combinations)

    existing_runs: set[str] = set()
    existing_param_sets: list[dict[str, float]] = []
    if not args.force_rerun:
        existing_runs, existing_param_sets = load_existing_runs(hdf5_file)
        if existing_runs:
            print(
                f"Resuming sweep: Found {len(existing_param_sets)}/{total_points} "
                f"already completed runs in '{hdf5_file}'."
            )

    print(
        f"Starting FULL GRID sweep for model '{model_name}' "
        f"({total_points} points, parameters: {', '.join(param_names)})..."
    )
    print(f"Results will be saved in '{hdf5_file}'")

    host_address, plecs_path = load_plecs_env()
    server = None

    with prevent_system_sleep():
        for count, combo in enumerate(combinations, 1):
            curr_params = {name: float(val) for name, val in zip(param_names, combo)}
            param_desc, run_name = build_run_identity(param_names, curr_params)

            if is_already_saved(curr_params, run_name, existing_runs, existing_param_sets):
                print(f"[{count}/{total_points}] Skipping {param_desc} (already saved)")
                continue

            if server is None:
                server = ensure_plecs_running(host_address, plecs_path)

            print(f"[{count}/{total_points}] Simulating {param_desc}...", end=" ", flush=True)
            try:
                time_vec, values_mat = run_plecs_simulation(
                    server,
                    model_path_abs,
                    sim_params=curr_params,
                    set_schematic_components=False,
                    close_after=True,
                )
                save_run_to_h5(hdf5_file, run_name, time_vec, values_mat, params_dict=curr_params)
                existing_runs.add(run_name)
                existing_param_sets.append({k: round(v, 8) for k, v in curr_params.items()})
                print("[OK]")
            except Exception as exc:
                print(f"[FAIL] ({exc})")
                # Reconnect on next iteration in case PLECS hung or restarted.
                server = None

    print(f"Sweep completed. Data saved in {hdf5_file}")


if __name__ == "__main__":
    main()
