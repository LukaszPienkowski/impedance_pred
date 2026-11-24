"""PLECS XML-RPC helpers, network registry, and HDF5/file I/O."""

import csv
import os
import re
import socket
import subprocess
import sys
import time
import xmlrpc.client

import h5py
import numpy as np
import pandas as pd
from dotenv import load_dotenv

SIGNAL_COLS = ("Signal_1", "Signal_2", "Signal_3")

NETWORKS = {
    "sieciowy_baza_v1": {
        "plecs": "models/sieciowy_baza_v1.plecs",
        "data": "data/sieciowy_baza_v1_sweep.h5",
        "model": "ml_models/sieciowy_baza_v1_impedance_model.joblib",
        "benchmark": "ml_models/var_benchmark_models.joblib",
        "aliases": ("baza_v1", "v1", "sieciowy_baza_v1.plecs", "maly", "baza", "sieciowy_baza"),
    },
    "with_load_local": {
        "plecs": "models/sieciowy_baza_15kV_with_load_local.plecs",
        "data": "data/sieciowy_baza_15kV_with_load_local_sweep.h5",
        "model": "ml_models/sieciowy_baza_15kV_with_load_local_impedance_model.joblib",
        "aliases": ("sieciowy_baza_15kV_with_load_local", "with_load", "load_local", "duzy_z_obciazeniem", "duzy_load", "15kv_load"),
    },
    "without_load_local": {
        "plecs": "models/sieciowy_baza_15kV_without_load_local.plecs",
        "data": "data/sieciowy_baza_15kV_without_load_local_sweep.h5",
        "model": "ml_models/sieciowy_baza_15kV_without_load_local_impedance_model.joblib",
        "aliases": ("sieciowy_baza_15kV_without_load_local", "without_load", "no_load", "duzy", "duzy_bez_obciazenia", "15kv", "duzy_model"),
    },
}


def parse_value(val):
    """Parses electrical values like '3.4mH', '500uH', '0.5m', '1.2 Ohm', '1.2 Ω'."""
    if val is None or isinstance(val, (int, float)):
        return None if val is None else float(val)
    s = str(val).strip().lower()
    if not s:
        return None
    for unit in ("ohma", "ohm", "om", "ω", "Ω"):
        if s.endswith(unit):
            return float(s[: -len(unit)].strip())
    if s.endswith("mh"):
        return float(s[:-2].strip()) * 1e-3
    if s.endswith(("uh", "μh", "µh")):
        return float(s[:-2].strip()) * 1e-6
    if s.endswith("m"):
        return float(s[:-1].strip()) * 1e-3
    if s.endswith("h"):
        return float(s[:-1].strip())
    return float(s)


def resolve_network(name):
    """Maps a network name, alias, or .plecs path to (key, info_dict)."""
    if not name:
        return "sieciowy_baza_v1", NETWORKS["sieciowy_baza_v1"]
    q = name.strip().lower()
    for key, info in NETWORKS.items():
        if q == key or q in info["aliases"] or q == os.path.basename(info["plecs"]).lower():
            return key, info
    if os.path.exists(name):
        return os.path.splitext(os.path.basename(name))[0], {"plecs": name, "data": None, "model": None, "aliases": ()}
    return name, None


def resolve_plecs_path(name, models_dir="models"):
    """Finds an existing .plecs file by name, alias, or path."""
    _, info = resolve_network(name)
    if info and info.get("plecs") and os.path.isfile(info["plecs"]):
        return info["plecs"]
    for path in (name, f"{name}.plecs", os.path.join(models_dir, name), os.path.join(models_dir, f"{name}.plecs")):
        if os.path.isfile(path) and path.endswith(".plecs"):
            return path
    return None


def connect_plecs():
    """Connects to PLECS XML-RPC server, launching PLECS if it is not responding."""
    load_dotenv(override=True)
    host = os.getenv("PLECS_HOST_ADDRESS", "http://localhost:1080/RPC2")
    plecs_exe = os.getenv("PLECS_PATH")

    socket.setdefaulttimeout(5.0)
    server = xmlrpc.client.ServerProxy(host)
    try:
        server.system.listMethods()
        print(f"[OK] Connected to PLECS at {host}")
    except Exception:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/IM", "plecs.exe"], capture_output=True)
            time.sleep(2)
        if not plecs_exe or not os.path.exists(plecs_exe):
            sys.exit(f"[ERROR] PLECS not running and executable not found: {plecs_exe}")
        subprocess.Popen([plecs_exe], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("Starting PLECS (waiting 15s)...")
        time.sleep(15)
        server = xmlrpc.client.ServerProxy(host)
    finally:
        socket.setdefaulttimeout(None)
    return server


def run_plecs(server, model_path, params=None, set_components=False):
    """Loads a .plecs model, runs XML-RPC simulation, closes it, and returns (time, values)."""
    model_abs = os.path.abspath(model_path)
    name = os.path.splitext(os.path.basename(model_abs))[0]
    params = dict(params or {})

    try:
        server.plecs.close(name)
    except Exception:
        pass

    try:
        server.plecs.load(model_abs)
        if set_components:
            for prefix, prop, key in (("Rg", "R", "Rg"), ("Lg", "L", "Lg")):
                if params.get(key) is not None:
                    for suffix in ("A", "B", "C", "A1", "B1", "C1"):
                        try:
                            server.plecs.set(f"{name}/{prefix}{suffix}", prop, str(params[key]))
                        except Exception:
                            pass

        res = server.plecs.simulate(name, {"ModelVars": params})
        t = np.asarray(res["Time"], dtype=np.float64)
        vals = np.asarray(res["Values"], dtype=np.float64)
        if len(t) == 0:
            raise RuntimeError("PLECS returned empty time vector.")
        return t, vals
    finally:
        try:
            server.plecs.close(name)
        except Exception:
            pass


def slice_window(time_vec, values, window=0.1, max_signals=None):
    """Slices the final `window` seconds of (time, values) into a DataFrame."""
    t = np.asarray(time_vec, dtype=np.float64)
    n = len(t)
    start = int(np.searchsorted(t, max(t[0], t[-1] - window))) if window else 0
    cols = {"Time": t[start:]}

    if values.ndim == 1:
        cols["Signal_1"] = np.asarray(values[start:], dtype=np.float64)
    elif values.shape[0] == n:
        sub = np.asarray(values[start:, :], dtype=np.float64)
        k = sub.shape[1] if max_signals is None else min(max_signals, sub.shape[1])
        for j in range(k):
            cols[f"Signal_{j + 1}"] = sub[:, j]
    else:
        sub = np.asarray(values[:, start:], dtype=np.float64)
        k = sub.shape[0] if max_signals is None else min(max_signals, sub.shape[0])
        for j in range(k):
            cols[f"Signal_{j + 1}"] = sub[j, :]
    return pd.DataFrame(cols)


def simulate_live(plecs_path, lg, rg, server=None, window=0.1):
    """Runs a live PLECS simulation for (Lg, Rg) and returns (df, lg, rg)."""
    server = server or connect_plecs()
    params = {k: float(v) for k, v in (("Lg", lg), ("Rg", rg)) if v is not None}
    t, vals = run_plecs(server, plecs_path, params=params, set_components=True)
    return slice_window(t, vals, window=window), lg, rg


def save_txt(path, time_vec, values):
    """Saves simulation output to a tab-separated file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    vals = np.asarray(values)
    if vals.ndim == 2 and vals.shape[0] != len(time_vec):
        vals = vals.T
    if vals.ndim == 1:
        vals = vals[:, None]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["Time"] + [f"Signal_{i + 1}" for i in range(vals.shape[1])])
        for t_i, row in zip(time_vec, vals):
            w.writerow([t_i, *row])
    print(f"[OK] Saved: {path}")


def save_h5(h5_path, run_name, time_vec, values, params=None):
    """Saves or overwrites a gzip-compressed simulation run in an HDF5 file."""
    os.makedirs(os.path.dirname(os.path.abspath(h5_path)), exist_ok=True)
    with h5py.File(h5_path, "a") as h5f:
        runs = h5f.require_group("runs")
        if run_name in runs:
            del runs[run_name]
        grp = runs.create_group(run_name)
        grp.create_dataset("Time", data=np.asarray(time_vec, dtype=np.float64), compression="gzip", compression_opts=4)
        grp.create_dataset("Values", data=np.asarray(values, dtype=np.float64), compression="gzip", compression_opts=4)
        for k, v in (params or {}).items():
            if v is not None:
                grp.attrs[k] = v


def load_h5_runs(h5_path, window=0.15):
    """Loads all runs from an HDF5 sweep file as DataFrames."""
    sims = []
    with h5py.File(h5_path, "r") as h5f:
        runs = h5f["runs"] if "runs" in h5f else h5f
        for key in runs:
            grp = runs[key]
            if len(grp["Time"]) == 0:
                continue
            df = slice_window(grp["Time"][:], grp["Values"], window=window)
            for k, v in grp.attrs.items():
                df[k] = v
            sims.append(df)
    return sims


def extract_params(filepath):
    """Extracts (Lg, Rg) floats from filenames like 'res_Lg_1.00e-03_Rg_0.02.txt'."""
    num = r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
    m = re.search(rf"Lg_({num})_Rg_({num})", os.path.basename(filepath))
    return (float(m.group(1)), float(m.group(2))) if m else (None, None)


def load_sample(path, lg=None, rg=None, idx=0, window=0.1):
    """Loads one simulation sample from .h5 (closest Lg/Rg or index), .txt, or .csv."""
    if not path.endswith(".h5"):
        df = pd.read_csv(path, sep="\t" if path.endswith(".txt") else ",")
        return df, *extract_params(path)

    with h5py.File(path, "r") as h5f:
        runs = h5f["runs"] if "runs" in h5f else h5f
        keys = list(runs.keys())
        chosen = keys[max(0, min(idx or 0, len(keys) - 1))]

        if lg is not None or rg is not None:
            best = float("inf")
            for k in keys:
                a = runs[k].attrs
                if "Lg" not in a or "Rg" not in a:
                    continue
                d = (0 if lg is None else ((float(a["Lg"]) - lg) / 1e-3) ** 2) + (
                    0 if rg is None else ((float(a["Rg"]) - rg) / 0.1) ** 2
                )
                if d < best:
                    best, chosen = d, k

        grp = runs[chosen]
        df = slice_window(grp["Time"][:], grp["Values"], window=window)
        lg_t = float(grp.attrs["Lg"]) if "Lg" in grp.attrs else None
        rg_t = float(grp.attrs["Rg"]) if "Rg" in grp.attrs else None
        return df, lg_t, rg_t


def load_kv_file(path):
    """Reads simple key=value text files into a dict."""
    params = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = (p.strip() for p in line.split("=", 1))
            try:
                params[k] = float(v)
            except ValueError:
                params[k] = v
    return params


def load_sweep_config(path):
    """Reads sweep grids (min/max/num or comma-separated lists) from a text file."""
    if not os.path.isfile(path):
        return None
    raw, grids = {}, {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = (p.strip() for p in line.split("=", 1))
            if "," in v:
                grids[k] = np.array([float(x) for x in v.split(",") if x.strip()])
            else:
                try:
                    raw[k] = float(v)
                except ValueError:
                    raw[k] = v

    for base in {k.rsplit("_", 1)[0] for k in raw if k.endswith(("_min", "_max", "_num"))}:
        if f"{base}_min" in raw and f"{base}_max" in raw:
            grids[base] = np.linspace(raw[f"{base}_min"], raw[f"{base}_max"], int(raw.get(f"{base}_num", 10)))
    return grids or None
