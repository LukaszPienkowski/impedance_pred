import os
import sys
import argparse
import itertools
import h5py
import numpy as np
import pandas as pd
import subprocess
from src.utils import save_run_to_h5, load_sweep_config_from_file

parser = argparse.ArgumentParser(description="Run parameter sweep for a PLECS model.")
parser.add_argument('--model', type=str, default="sieciowy_baza_15kV_without_load_local", help="Model name (default: 'sieciowy_baza_15kV_without_load_local')")
parser.add_argument('--config', type=str, default=None, help="Custom sweep parameter config file path")
parser.add_argument('--num-lg', type=int, default=10, help="Fallback number of Lg sweep points if no config file")
parser.add_argument('--num-rg', type=int, default=10, help="Fallback number of Rg sweep points if no config file")
parser.add_argument('--force-rerun', action='store_true', help="Force re-simulating existing runs in HDF5 file")
args = parser.parse_args()

model_name = os.path.splitext(os.path.basename(args.model))[0]
params_file = f"models/{model_name}_parameters.txt"
result_file = f"data/{model_name}_result.txt"
hdf5_file = f"data/{model_name}_sweep.h5"

config_file = args.config or f"models/{model_name}_sweep_config.txt"
sweep_config = load_sweep_config_from_file(config_file)

if not sweep_config:
    print(f"Notice: Custom sweep config not found at '{config_file}', using fallback Lg and Rg grid ranges.")
    sweep_config = {
        'Lg': np.linspace(0, 1000e-6, args.num_lg),
        'Rg': np.linspace(0, 0.2, args.num_rg)
    }

# Enforce explicit parameter order for consistency: SCR -> Lg -> Rg
preferred_order = ['SCR', 'Lg', 'Rg']
param_names = [p for p in preferred_order if p in sweep_config] + [p for p in sweep_config if p not in preferred_order]
param_values_lists = [sweep_config[k] for k in param_names]

combinations = list(itertools.product(*param_values_lists))
total_points = len(combinations)

existing_runs = set()
existing_param_sets = []

if not args.force_rerun and os.path.exists(hdf5_file):
    try:
        with h5py.File(hdf5_file, 'r') as h5f:
            runs_group = h5f['runs'] if 'runs' in h5f else h5f
            for rname in runs_group.keys():
                existing_runs.add(rname)
                grp = runs_group[rname]
                p_dict = {k: round(float(v), 8) for k, v in grp.attrs.items()}
                existing_param_sets.append(p_dict)
        if existing_runs:
            print(f"Resuming sweep: Found {len(existing_param_sets)}/{total_points} already completed runs in '{hdf5_file}'.")
    except Exception as e:
        print(f"Notice: Could not read existing runs: {e}")

print(f"Starting FULL GRID sweep for model '{model_name}' ({total_points} points, parameters: {', '.join(param_names)})...")
print(f"Results will be saved in '{hdf5_file}'")

def is_already_saved(curr_p, run_n):
    if run_n in existing_runs:
        return True
    curr_rounded = {k: round(float(v), 8) for k, v in curr_p.items()}
    for p_set in existing_param_sets:
        if all(k in p_set and abs(p_set[k] - curr_rounded[k]) < 1e-7 for k in curr_rounded):
            return True
    return False

try:
    for count, combo in enumerate(combinations, 1):
        curr_params = {name: val for name, val in zip(param_names, combo)}
        
        param_str_parts = []
        run_name_parts = ["res"]
        for k in param_names:
            v = curr_params[k]
            if isinstance(v, (float, int)):
                if abs(v) > 0 and (abs(v) < 0.01 or abs(v) >= 1000):
                    val_str = f"{v:.2e}"
                elif isinstance(v, float) and v == round(v, 2):
                    val_str = f"{v:.2f}"
                else:
                    val_str = f"{v}"
            else:
                val_str = str(v)
            param_str_parts.append(f"{k}={val_str}")
            run_name_parts.append(f"{k}_{val_str}")
            
        param_desc = ", ".join(param_str_parts)
        run_name = "_".join(run_name_parts)
        
        if is_already_saved(curr_params, run_name):
            print(f"[{count}/{total_points}] Skipping {param_desc} (already saved)")
            continue

        # Leftover result recovery (e.g. interrupted right after simulation by Sleep mode)
        if os.path.exists(result_file):
            try:
                df_raw = pd.read_csv(result_file, sep='\t')
                time_vec = df_raw['Time'].values
                signal_cols = [c for c in df_raw.columns if c != 'Time']
                values_mat = df_raw[signal_cols].values
                save_run_to_h5(hdf5_file, run_name, time_vec, values_mat, params_dict=curr_params)
                os.remove(result_file)
                print(f"[{count}/{total_points}] Recovered & saved leftover result for {param_desc} -> [OK]")
                continue
            except Exception as rec_err:
                print(f"Notice: Could not parse leftover result file ({rec_err}). Removing stale file.")
                os.remove(result_file)

        with open(params_file, "w") as f:
            for k, v in curr_params.items():
                f.write(f"{k}={v}\n")
        
        print(f"[{count}/{total_points}] Simulating {param_desc}...", end=" ", flush=True)
        
        res = subprocess.run([sys.executable, "main.py", "--model", model_name], capture_output=True, text=True)
        
        if os.path.exists(result_file):
            try:
                df_raw = pd.read_csv(result_file, sep='\t')
                time_vec = df_raw['Time'].values
                signal_cols = [c for c in df_raw.columns if c != 'Time']
                values_mat = df_raw[signal_cols].values
                
                save_run_to_h5(hdf5_file, run_name, time_vec, values_mat, params_dict=curr_params)
                os.remove(result_file)
                print("[OK]")
            except Exception as e:
                print(f"[FAIL] (Error saving to HDF5: {e})")
        else:
            print("[FAIL] (Result file missing)")

finally:
    if os.path.exists(params_file):
        os.remove(params_file)
    if os.name == 'nt':
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)  # Reset ES_CONTINUOUS
        except Exception:
            pass

print(f"Sweep completed. Data saved in {hdf5_file}")
