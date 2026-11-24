"""Run a resumable PLECS parameter sweep and store results in HDF5."""

import argparse
import itertools
import os
import sys

import h5py
import numpy as np

from src.plecs import connect_plecs, load_sweep_config, resolve_plecs_path, run_plecs, save_h5


def fmt_val(v):
    f = float(v)
    if abs(f) > 0 and (abs(f) < 0.01 or abs(f) >= 1000):
        return f"{f:.2e}"
    return f"{f:.2f}" if f == round(f, 2) else f"{f}"


def run_key(names, params):
    return "res_" + "_".join(f"{k}_{fmt_val(params[k])}" for k in names)


def load_done(h5_path):
    names, param_sets = set(), []
    if os.path.exists(h5_path):
        with h5py.File(h5_path, "r") as f:
            grp = f["runs"] if "runs" in f else f
            for k in grp:
                names.add(k)
                param_sets.append({a: round(float(v), 8) for a, v in grp[k].attrs.items()})
    return names, param_sets


def already_saved(params, key, done_names, done_params):
    if key in done_names:
        return True
    cur = {k: round(float(v), 8) for k, v in params.items()}
    return any(all(k in p and abs(p[k] - cur[k]) < 1e-7 for k in cur) for p in done_params)


def set_sleep_inhibition(enable):
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if enable else 0x80000000)
        except Exception:
            pass


def main():
    p = argparse.ArgumentParser(description="Run PLECS grid parameter sweep.")
    p.add_argument("--model", default="sieciowy_baza_15kV_without_load_local")
    p.add_argument("--config", default=None)
    p.add_argument("--num-lg", type=int, default=10)
    p.add_argument("--num-rg", type=int, default=10)
    p.add_argument("--force-rerun", action="store_true")
    args = p.parse_args()

    model_path = resolve_plecs_path(args.model)
    if not model_path:
        sys.exit(f"Model not found: {args.model}")

    stem = os.path.splitext(os.path.basename(model_path))[0]
    h5_path = f"data/{stem}_sweep.h5"
    grid = load_sweep_config(args.config or f"models/{stem}_sweep_config.txt") or {
        "Lg": np.linspace(0, 1e-3, args.num_lg),
        "Rg": np.linspace(0, 0.2, args.num_rg),
    }

    order = [k for k in ("SCR", "Lg", "Rg") if k in grid] + [k for k in grid if k not in ("SCR", "Lg", "Rg")]
    combos = list(itertools.product(*(grid[k] for k in order)))
    done_names, done_params = (set(), []) if args.force_rerun else load_done(h5_path)

    print(f"Sweep '{stem}': {len(combos)} points ({len(done_names)} already saved) -> {h5_path}")
    server = None
    set_sleep_inhibition(True)
    try:
        for i, values in enumerate(combos, 1):
            params = {k: float(v) for k, v in zip(order, values)}
            key = run_key(order, params)
            if already_saved(params, key, done_names, done_params):
                print(f"[{i}/{len(combos)}] Skip {key}")
                continue

            server = server or connect_plecs()
            print(f"[{i}/{len(combos)}] Simulating {key}...", end=" ", flush=True)
            try:
                t, vals = run_plecs(server, model_path, params=params)
                save_h5(h5_path, key, t, vals, params=params)
                done_names.add(key)
                done_params.append({k: round(v, 8) for k, v in params.items()})
                print("[OK]")
            except Exception as e:
                print(f"[FAIL] {e}")
                server = None
    finally:
        set_sleep_inhibition(False)


if __name__ == "__main__":
    main()
