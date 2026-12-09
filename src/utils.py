import xmlrpc.client
import os
import csv
import subprocess
import time
import sys
import glob
import re
import socket

import pandas as pd
import numpy as np
from scipy.interpolate import interp1d
from statsmodels.tsa.api import VAR
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
import joblib


def close_plecs_process():
    """Forces termination of PLECS process if running or frozen."""
    try:
        if os.name == 'nt':
            subprocess.run(["taskkill", "/F", "/IM", "plecs.exe"], capture_output=True, text=True)
        elif sys.platform == 'darwin':
            subprocess.run(["pkill", "-x", "PLECS"], capture_output=True, text=True)
        time.sleep(2)
    except Exception:
        pass

def ensure_plecs_running(host_address, plecs_path):
    """Checks if PLECS is running via XML-RPC. If not, attempts to start it."""
    # Set default socket timeout to 5 seconds to prevent indefinite blocking
    socket.setdefaulttimeout(5.0)
    print(f"Connecting to PLECS server at {host_address}...")
    server = xmlrpc.client.ServerProxy(host_address)
    try:
        # Check if server is responsive
        server.system.listMethods()
        print("[OK] PLECS is already running and responding.")
    except (ConnectionRefusedError, Exception) as e:
        print(f"! PLECS not responding ({e}). Cleaning up stale processes and attempting restart...")
        close_plecs_process()
        try:
            if plecs_path and os.path.exists(plecs_path):
                # Start PLECS process detached so child processes (e.g. embedded Octave) survive script exit
                if sys.platform == 'darwin' and ".app" in plecs_path:
                    app_bundle = plecs_path.split(".app")[0] + ".app"
                    subprocess.Popen(["open", "-a", app_bundle], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                else:
                    subprocess.Popen([plecs_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                print("Waiting for PLECS XML-RPC server to initialize (up to 15 seconds)...")
                server = xmlrpc.client.ServerProxy(host_address)
                connected = False
                for _ in range(15):
                    time.sleep(1)
                    try:
                        server.system.listMethods()
                        connected = True
                        break
                    except Exception:
                        pass
                if not connected:
                    raise ConnectionError(f"PLECS started, but XML-RPC did not respond at {host_address}.")
                print("[OK] PLECS started successfully.")
            else:
                raise FileNotFoundError(f"PLECS executable not found at {plecs_path}")
        except Exception as start_e:
            print(f"[ERROR] Could not start PLECS: {start_e}")
            print("Please make sure PLECS is installed and XML-RPC is enabled (port 1080).")
            sys.exit(1)
    # Restore default socket timeout to None for long simulation runs
    socket.setdefaulttimeout(None)
    return server

def load_params_from_file(param_file_path):
    """Reads parameters from a text file (Format: Name=Value per line)."""
    params = {}
    try:
        with open(param_file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    key, value = line.split("=", 1)
                    key = key.strip()
                    value = value.strip()
                    try:
                        params[key] = float(value)
                    except ValueError:
                        params[key] = value 
        print(f"Loaded parameters from {os.path.basename(param_file_path)}: {params}")
    except Exception as e:
        print(f"Warning: Could not read parameter file: {e}")
    return params

def load_sweep_config_from_file(config_file_path):
    """
    Reads parameter sweep config from a text file.
    Supports either min/max/num specifications (e.g. Lg_min=0, Lg_max=0.001, Lg_num=10)
    or comma-separated lists of values (e.g. Lg=0, 1e-4, 2e-4, 5e-4).
    Returns a dictionary mapping parameter names to numpy arrays of values.
    """
    if not os.path.isfile(config_file_path):
        return None

    raw_keys = {}
    explicit_lists = {}

    try:
        with open(config_file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    key, val_str = line.split("=", 1)
                    key = key.strip()
                    val_str = val_str.strip()
                    if "," in val_str:
                        try:
                            vals = [float(v.strip()) for v in val_str.split(",") if v.strip()]
                            explicit_lists[key] = np.array(vals)
                        except ValueError:
                            pass
                    else:
                        try:
                            raw_keys[key] = float(val_str)
                        except ValueError:
                            raw_keys[key] = val_str

        sweep_grids = {}
        for k, v in explicit_lists.items():
            sweep_grids[k] = v

        param_bases = set()
        for k in raw_keys.keys():
            if k.endswith("_min") or k.endswith("_max") or k.endswith("_num"):
                param_base = k.rsplit("_", 1)[0]
                param_bases.add(param_base)

        for base in param_bases:
            min_k = f"{base}_min"
            max_k = f"{base}_max"
            num_k = f"{base}_num"

            if min_k in raw_keys and max_k in raw_keys:
                v_min = float(raw_keys[min_k])
                v_max = float(raw_keys[max_k])
                v_num = int(raw_keys.get(num_k, 10))
                sweep_grids[base] = np.linspace(v_min, v_max, v_num)

        if sweep_grids:
            print(f"Loaded sweep config from {os.path.basename(config_file_path)}: {list(sweep_grids.keys())}")
        return sweep_grids
    except Exception as e:
        print(f"Warning: Could not read sweep config file: {e}")
        return None


def run_experiment(server, model_path_abs, simulation_parameters, output_folder):
    model_filename = os.path.basename(model_path_abs)
    model_name_only = os.path.splitext(model_filename)[0]
    
    try:
        print(f"-> Processing model: {model_filename}...")
        
        print(f"Loading: {model_path_abs}")
        server.plecs.load(model_path_abs)
        
        opts = {
            'ModelVars': simulation_parameters
        }
        
        print(f"Starting simulation for '{model_name_only}'...")
        # Get data from PLECS
        result_raw = server.plecs.simulate(model_name_only, opts)
        
        try:
            if isinstance(result_raw, dict) and 'Time' in result_raw and 'Values' in result_raw:
                time_vector = result_raw['Time']
                values_matrix = result_raw['Values']
            else:
                raise ValueError(f"Unexpected simulation output structure: {type(result_raw)}")

            if not list(time_vector):
                print("[WARNING] Simulation returned empty results. Ensure your model has top-level Signal Outport blocks.")
                return

            output_filename = f"{model_name_only}_result.txt"
            save_results(output_folder, output_filename, time_vector, values_matrix)
            
        except Exception as parse_e:
            print(f"[ERROR] Failed to parse simulation results: {parse_e}")
            
    except Exception as e:
        print(f"[ERROR] Simulation failed for {model_filename}: {e}")
    finally:
        # Close model tab in PLECS to free workspace memory and prevent tab accumulation
        try:
            server.plecs.close(model_name_only)
        except Exception:
            pass

def save_results(output_folder, filename, time, values):
    output_folder = os.path.abspath(output_folder)
    os.makedirs(output_folder, exist_ok=True)
    full_path = os.path.join(output_folder, filename)

    try:
        with open(full_path, mode='w', newline='') as file:
            writer = csv.writer(file, delimiter='\t')
            headers = ["Time"] + [f"Signal_{i+1}" for i in range(len(values))]
            writer.writerow(headers)
            
            for i in range(len(time)):
                # Check if values is multidimensional
                if hasattr(values[0], "__len__") and not isinstance(values[0], (str, bytes)):
                    row = [time[i]] + [values[j][i] for j in range(len(values))]
                else:
                    row = [time[i]] + [values[i]]
                writer.writerow(row)
                
        print(f"[OK] Results saved to: {full_path}")
    except Exception as e:
        print(f"[ERROR] Saving file failed: {e}")

def save_run_to_h5(h5_path, run_name, time_vector, values_matrix, params_dict=None):
    """Saves or updates a simulation run inside an HDF5 file with gzip compression."""
    import h5py
    import numpy as np

    h5_dir = os.path.dirname(os.path.abspath(h5_path))
    if h5_dir:
        os.makedirs(h5_dir, exist_ok=True)

    with h5py.File(h5_path, 'a') as h5f:
        runs_group = h5f.require_group('runs')
        if run_name in runs_group:
            del runs_group[run_name]
        
        grp = runs_group.create_group(run_name)
        time_arr = np.asarray(time_vector, dtype=np.float64)
        val_arr = np.asarray(values_matrix, dtype=np.float64)

        grp.create_dataset('Time', data=time_arr, compression='gzip', compression_opts=4)
        grp.create_dataset('Values', data=val_arr, compression='gzip', compression_opts=4)

        if params_dict:
            for k, v in params_dict.items():
                if v is not None:
                    grp.attrs[k] = v

    print(f"[OK] Saved {run_name} to HDF5: {h5_path}")

def load_sweep_from_h5(h5_path, window_sec=0.15):
    """Loads simulation runs from an HDF5 sweep file into a list of pandas DataFrames."""
    import h5py
    import pandas as pd
    import numpy as np

    if not os.path.exists(h5_path):
        raise FileNotFoundError(f"HDF5 file not found: {h5_path}")

    all_sims = []
    with h5py.File(h5_path, 'r') as h5f:
        runs_group = h5f['runs'] if 'runs' in h5f else h5f
        for run_name in runs_group.keys():
            grp = runs_group[run_name]
            time_ds = grp['Time']
            total_pts = len(time_ds)
            if total_pts == 0:
                continue

            time_vec = time_ds[:]
            t_end = time_vec[-1]
            idx_start = int(np.searchsorted(time_vec, max(time_vec[0], t_end - window_sec)))

            time_vec = time_vec[idx_start:]
            val_ds = grp['Values']
            
            data_dict = {'Time': time_vec}
            if val_ds.ndim == 1:
                data_dict['Signal_1'] = val_ds[idx_start:]
            elif val_ds.ndim == 2:
                if val_ds.shape[0] == total_pts:
                    vals_sub = val_ds[idx_start:, :]
                    for j in range(vals_sub.shape[1]):
                        data_dict[f'Signal_{j+1}'] = vals_sub[:, j]
                else:
                    vals_sub = val_ds[:, idx_start:]
                    for j in range(vals_sub.shape[0]):
                        data_dict[f'Signal_{j+1}'] = vals_sub[j, :]

            params = {k: grp.attrs[k] for k in grp.attrs.keys()}
            df = pd.DataFrame(data_dict)
            for k, v in params.items():
                df[k] = v
            all_sims.append(df)

    return all_sims

def extract_params(filepath):
    """Extracts Lg and Rg parameter values from filename patterns like Lg_1.00e-03_Rg_0.02."""
    filename = os.path.basename(filepath)
    match = re.search(r'Lg_([0-9eE.+-]+?)_Rg_([0-9eE.+-]+?)(?:\.txt|\b|$)', filename)
    if match:
        try:
            return float(match.group(1).rstrip('.')), float(match.group(2).rstrip('.'))
        except ValueError:
            pass
    return None, None

def park_transformation(df, freq=50):
    """Applies Park (dq0) transformation to 3-phase signals Signal_1, Signal_2, Signal_3."""
    t = df['Time'].values
    theta = 2 * np.pi * freq * t
    v_a, v_b, v_c = df['Signal_1'], df['Signal_2'], df['Signal_3']
    vd = (2/3) * (v_a * np.cos(theta) + v_b * np.cos(theta - 2*np.pi/3) + v_c * np.cos(theta + 2*np.pi/3))
    vq = -(2/3) * (v_a * np.sin(theta) + v_b * np.sin(theta - 2*np.pi/3) + v_c * np.sin(theta + 2*np.pi/3))
    return pd.DataFrame({'Vd': vd, 'Vq': vq})

def load_and_resample(data_source="data/sweep_results.h5", fs=10000):
    """Loads simulation runs from an HDF5 file or directory of TXT files and resamples them."""
    dt = 1 / fs
    raw_sims = []

    if os.path.isfile(data_source) and data_source.endswith('.h5'):
        print(f"Loading simulation sweep from HDF5 file: {data_source}...")
        raw_sims = load_sweep_from_h5(data_source)
    elif os.path.exists("data/sweep_results.h5"):
        print("Loading simulation sweep from default HDF5 file: data/sweep_results.h5...")
        raw_sims = load_sweep_from_h5("data/sweep_results.h5")
    elif os.path.isdir(data_source):
        files = glob.glob(os.path.join(data_source, "res_Lg_*_Rg_*.txt"))
        if not files:
            files = glob.glob(os.path.join(data_source, "*", "res_Lg_*_Rg_*.txt"))
        if not files:
            return []
        print(f"Loading {len(files)} TXT files from {data_source}...")
        for f in files:
            lg, rg = extract_params(f)
            if lg is None: continue
            try:
                df_raw = pd.read_csv(f, sep='\t')
                df_raw['Lg'] = lg
                df_raw['Rg'] = rg
                raw_sims.append(df_raw)
            except Exception as e:
                print(f"Error processing {f}: {e}")

    if not raw_sims:
        print("No simulation data found.")
        return []

    print(f"Resampling {len(raw_sims)} simulations at fs={fs}Hz...")
    all_sims = []
    for df_raw in raw_sims:
        try:
            param_cols = [c for c in df_raw.columns if c not in ['Time', 'Signal_1', 'Signal_2', 'Signal_3']]
            t_end = df_raw['Time'].iloc[-1]
            t_new = np.arange(t_end - 0.1, t_end, dt)
            resampled_data = {'Time': t_new}
            for col in ['Signal_1', 'Signal_2', 'Signal_3']:
                f_interp = interp1d(df_raw['Time'], df_raw[col], kind='linear', fill_value="extrapolate")
                noise = np.random.normal(0, 1e-6, size=len(t_new))
                resampled_data[col] = f_interp(t_new) + noise
            df_res = pd.DataFrame(resampled_data)
            df_dq = park_transformation(df_res)
            for pc in param_cols:
                df_dq[pc] = df_raw[pc].iloc[0]
            all_sims.append(df_dq)
        except Exception as e:
            print(f"Error during resampling: {e}")
    return all_sims

def evaluate_and_save_model(all_sims, model_path='ml_models/impedance_model.joblib', metrics_path=None):
    """Trains a VAR feature extraction + RandomForest model on DQ signals, saves the model and writes evaluation metrics to TXT."""
    print("\n--- Training DQ Model ---")
    features = []
    targets = []
    max_p = 10

    target_cols = ['Lg', 'Rg']
    
    for i, df in enumerate(all_sims):
        f_dq = VAR(df[['Vd', 'Vq']]).fit(max_p).params.values.flatten()
        features.append(f_dq)
        targets.append([df[c].iloc[0] for c in target_cols])

    X, y = np.array(features), np.array(targets)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    regr = MultiOutputRegressor(RandomForestRegressor(n_estimators=250, random_state=42))
    regr.fit(X_train_s, y_train)
    
    y_pred = regr.predict(X_test_s)
    metrics = {}
    print(f"\nDQ Model Evaluation Results (Targets: {', '.join(target_cols)}):")
    for i, name in enumerate(target_cols):
        rmse = np.sqrt(mean_squared_error(y_test[:, i], y_pred[:, i]))
        mae = mean_absolute_error(y_test[:, i], y_pred[:, i])
        mean_true = np.mean(np.abs(y_test[:, i]))
        range_true = np.ptp(y_test[:, i])
        mae_pct_mean = (mae / mean_true * 100) if mean_true > 0 else 0.0
        mae_pct_range = (mae / range_true * 100) if range_true > 0 else 0.0
        metrics[name] = {'RMSE': rmse, 'MAE': mae, 'MAE_PCT_MEAN': mae_pct_mean, 'MAE_PCT_RANGE': mae_pct_range}
        print(f"{name}: RMSE = {rmse:.4e}, MAE = {mae:.4e}, MAE% (mean) = {mae_pct_mean:.2f}%, MAE% (range) = {mae_pct_range:.2f}%")

    # Ensure model directory exists
    model_dir = os.path.dirname(os.path.abspath(model_path))
    if model_dir:
        os.makedirs(model_dir, exist_ok=True)

    model_data = {
        'regressor': regr,
        'scaler': scaler,
        'max_p': max_p,
        'fs': 10000,
        'target_cols': target_cols
    }
    joblib.dump(model_data, model_path)
    print(f"\n[OK] DQ Model saved to '{model_path}'")

    # Determine metrics file path
    if metrics_path is None:
        base_no_ext = os.path.splitext(model_path)[0]
        metrics_path = f"{base_no_ext}_metrics.txt"

    metrics_dir = os.path.dirname(os.path.abspath(metrics_path))
    if metrics_dir:
        os.makedirs(metrics_dir, exist_ok=True)

    with open(metrics_path, 'w', encoding='utf-8') as f:
        f.write("=== DQ Model Evaluation Metrics ===\n")
        f.write(f"Model File: {os.path.basename(model_path)}\n")
        f.write(f"Total Samples: {len(all_sims)}\n")
        f.write(f"Train/Test Split: 80% / 20%\n")
        f.write(f"VAR Max Lag (max_p): {max_p}\n\n")
        for name in metrics.keys():
            f.write(f"{name}:\n")
            f.write(f"  RMSE          : {metrics[name]['RMSE']:.6e}\n")
            f.write(f"  MAE           : {metrics[name]['MAE']:.6e}\n")
            f.write(f"  MAE% (mean)   : {metrics[name]['MAE_PCT_MEAN']:.2f}%\n")
            f.write(f"  MAE% (range)  : {metrics[name]['MAE_PCT_RANGE']:.2f}%\n\n")

    print(f"[OK] Evaluation metrics saved to '{metrics_path}'")
    return metrics

def evaluate_pretrained_model(all_sims, model_path='ml_models/impedance_model.joblib', eval_indices=None):
    """Evaluates a pre-trained joblib model on all_sims dataset and returns metrics dictionary."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    data = joblib.load(model_path)
    regr = data['regressor']
    scaler = data['scaler']
    max_p = data.get('max_p', 10)
    
    model_target_cols = data.get('target_cols', ['Lg', 'Rg'])
    if len(model_target_cols) != getattr(regr, 'n_outputs_', len(model_target_cols)):
        model_target_cols = ['Lg', 'Rg']

    features = []
    dataset_targets = {}
    
    sims_to_eval = [all_sims[i] for i in eval_indices] if eval_indices is not None else all_sims

    for c in model_target_cols:
        if c in sims_to_eval[0].columns:
            dataset_targets[c] = [df[c].iloc[0] for df in sims_to_eval]
            
    if not dataset_targets:
        raise ValueError(f"None of model target columns {model_target_cols} found in dataset columns: {list(sims_to_eval[0].columns)}")

    for df in sims_to_eval:
        f_dq = VAR(df[['Vd', 'Vq']]).fit(max_p).params.values.flatten()
        features.append(f_dq)

    X = np.array(features)
    X_s = scaler.transform(X)
    y_pred = regr.predict(X_s)
    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(-1, 1)

    metrics = {}
    print(f"\nEvaluating Pretrained Model ({os.path.basename(model_path)}) on Dataset ({len(sims_to_eval)} samples):")
    for i, name in enumerate(model_target_cols):
        if name in dataset_targets:
            y_true = np.array(dataset_targets[name])
            pred_col = y_pred[:, i]
            rmse = np.sqrt(mean_squared_error(y_true, pred_col))
            mae = mean_absolute_error(y_true, pred_col)
            mean_true = np.mean(np.abs(y_true))
            range_true = np.ptp(y_true)
            mae_pct_mean = (mae / mean_true * 100) if mean_true > 0 else 0.0
            mae_pct_range = (mae / range_true * 100) if range_true > 0 else 0.0
            metrics[name] = {'RMSE': rmse, 'MAE': mae, 'MAE_PCT_MEAN': mae_pct_mean, 'MAE_PCT_RANGE': mae_pct_range}
            print(f"  {name}: RMSE = {rmse:.4e}, MAE = {mae:.4e}, MAE% (mean) = {mae_pct_mean:.2f}%, MAE% (range) = {mae_pct_range:.2f}%")

    return metrics




