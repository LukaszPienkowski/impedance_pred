"""PLECS Standalone XML-RPC client, process lifecycle, and live simulation helpers."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import xmlrpc.client
from typing import Any

import numpy as np
import pandas as pd

from src.config import DEFAULT_WINDOW_SEC, load_plecs_env
from src.io_utils import save_results, slice_steady_state_dataframe

RG_COMPONENT_NAMES = ("RgA", "RgB", "RgC", "RgA1", "RgB1", "RgC1")
LG_COMPONENT_NAMES = ("LgA", "LgB", "LgC", "LgA1", "LgB1", "LgC1")


def close_plecs_process() -> None:
    """Forces termination of plecs.exe process on Windows if running or frozen."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/IM", "plecs.exe"], capture_output=True, text=True)
        time.sleep(2)
    except Exception:
        pass


def ensure_plecs_running(host_address: str, plecs_path: str | None) -> xmlrpc.client.ServerProxy:
    """Connects to PLECS XML-RPC server, launching PLECS Standalone if unresponsive."""
    socket.setdefaulttimeout(5.0)
    print(f"Connecting to PLECS server at {host_address}...")
    server = xmlrpc.client.ServerProxy(host_address)
    try:
        server.system.listMethods()
        print("[OK] PLECS is already running and responding.")
    except Exception as exc:
        print(f"! PLECS not responding ({exc}). Cleaning up stale processes and attempting restart...")
        close_plecs_process()
        try:
            if plecs_path and os.path.exists(plecs_path):
                subprocess.Popen([plecs_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                print("Waiting for PLECS to initialize (15 seconds)...")
                time.sleep(15)
                server = xmlrpc.client.ServerProxy(host_address)
                print("[OK] PLECS started successfully.")
            else:
                raise FileNotFoundError(f"PLECS executable not found at {plecs_path}")
        except Exception as start_exc:
            print(f"[ERROR] Could not start PLECS: {start_exc}")
            print("Please make sure PLECS is installed and XML-RPC is enabled (port 1080).")
            sys.exit(1)
    finally:
        socket.setdefaulttimeout(None)
    return server


def set_circuit_impedance(
    server: xmlrpc.client.ServerProxy,
    model_name: str,
    lg: float | None = None,
    rg: float | None = None,
) -> None:
    """Sets schematic component L/R parameters on known grid impedance blocks if present."""
    if rg is not None:
        for comp in RG_COMPONENT_NAMES:
            try:
                server.plecs.set(f"{model_name}/{comp}", "R", str(rg))
            except Exception:
                pass

    if lg is not None:
        for comp in LG_COMPONENT_NAMES:
            try:
                server.plecs.set(f"{model_name}/{comp}", "L", str(lg))
            except Exception:
                pass


def run_plecs_simulation(
    server: xmlrpc.client.ServerProxy,
    model_path_abs: str,
    sim_params: dict[str, Any] | None = None,
    set_schematic_components: bool = False,
    close_after: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Loads a .plecs model, runs XML-RPC simulation, and returns (time_vec, values_mat)."""
    model_name = os.path.splitext(os.path.basename(model_path_abs))[0]
    params = dict(sim_params or {})

    # Close stale instance if already open to prevent 'Ambiguous circuit path'.
    try:
        server.plecs.close(model_name)
    except Exception:
        pass

    try:
        server.plecs.load(model_path_abs)

        if set_schematic_components:
            set_circuit_impedance(server, model_name, lg=params.get("Lg"), rg=params.get("Rg"))

        opts = {"ModelVars": params}
        result_raw = server.plecs.simulate(model_name, opts)

        if not isinstance(result_raw, dict) or "Time" not in result_raw or "Values" not in result_raw:
            raise ValueError(f"Unexpected simulation output structure: {type(result_raw)}")

        time_vec = np.asarray(result_raw["Time"], dtype=np.float64)
        values_mat = np.asarray(result_raw["Values"], dtype=np.float64)
        if len(time_vec) == 0:
            raise RuntimeError(
                "Simulation returned empty results. Ensure your model has top-level Signal Outport blocks."
            )
        return time_vec, values_mat
    finally:
        if close_after:
            try:
                server.plecs.close(model_name)
            except Exception:
                pass


def run_experiment(
    server: xmlrpc.client.ServerProxy,
    model_path_abs: str,
    simulation_parameters: dict[str, Any],
    output_folder: str,
) -> None:
    """Runs a single PLECS model simulation and writes the results to a TSV file."""
    model_filename = os.path.basename(model_path_abs)
    model_name_only = os.path.splitext(model_filename)[0]
    try:
        print(f"-> Processing model: {model_filename}...")
        print(f"Loading: {model_path_abs}")
        print(f"Starting simulation for '{model_name_only}'...")
        time_vector, values_matrix = run_plecs_simulation(
            server,
            model_path_abs,
            sim_params=simulation_parameters,
            set_schematic_components=False,
            close_after=True,
        )
        output_filename = f"{model_name_only}_result.txt"
        save_results(output_folder, output_filename, time_vector, values_matrix)
    except Exception as exc:
        print(f"[ERROR] Simulation failed for {model_filename}: {exc}")


def simulate_live_plecs(
    plecs_path: str,
    lg: float | None,
    rg: float | None,
    server: xmlrpc.client.ServerProxy | None = None,
    window_sec: float = DEFAULT_WINDOW_SEC,
) -> tuple[pd.DataFrame, float | None, float | None]:
    """Runs a live PLECS simulation with specified (Lg, Rg) and returns the steady-state DataFrame."""
    if server is None:
        host, plecs_bin = load_plecs_env()
        print(f"-> Łączenie z serwerem PLECS XML-RPC ({host})...")
        server = ensure_plecs_running(host, plecs_bin)

    model_path_abs = os.path.abspath(plecs_path)
    model_name = os.path.splitext(os.path.basename(plecs_path))[0]

    sim_params: dict[str, float] = {}
    if lg is not None:
        sim_params["Lg"] = float(lg)
    if rg is not None:
        sim_params["Rg"] = float(rg)

    print(f"-> Ładowanie modelu PLECS: {model_path_abs}...")
    print(f"-> Solwer PLECS: uruchamianie symulacji na modelu '{model_name}' (Lg={lg} H, Rg={rg} Ohm)...")

    time_vec, val_mat = run_plecs_simulation(
        server,
        model_path_abs,
        sim_params=sim_params,
        set_schematic_components=True,
        close_after=True,
    )
    df_raw = slice_steady_state_dataframe(time_vec, val_mat, window_sec=window_sec)
    print(f"-> Pomyślnie zebrano dane z symulacji ({len(df_raw)} próbek).")
    return df_raw, lg, rg
