"""Entry point for running a single PLECS model simulation via XML-RPC."""

from __future__ import annotations

import argparse
import os
import sys

from src.config import DEFAULT_DATA_DIR, DEFAULT_MODELS_DIR, load_plecs_env, resolve_model_path
from src.io_utils import load_params_from_file
from src.plecs_client import ensure_plecs_running, run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Process a single PLECS model.")
    parser.add_argument(
        "--model",
        type=str,
        default="sieciowy_baza_15kV",
        help="Name or path of the .plecs model to simulate (default: 'sieciowy_baza_15kV')",
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default=DEFAULT_MODELS_DIR,
        help="Path to folder with .plecs models (default: 'models')",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_DATA_DIR,
        help="Path to save results (default: 'data')",
    )
    args = parser.parse_args()

    target_model = resolve_model_path(args.model, args.models_dir)
    if not target_model:
        print(f"Error: .plecs model file not found for: '{args.model}' in '{args.models_dir}'")
        sys.exit(1)

    full_model_path = os.path.abspath(target_model)
    model_filename = os.path.basename(target_model)
    param_file = f"{os.path.splitext(target_model)[0]}_parameters.txt"

    print(f"Selected model: {model_filename}")

    sim_params = {}
    if os.path.isfile(param_file):
        sim_params = load_params_from_file(param_file)
    else:
        print(
            f"Notice: No parameter file found ({os.path.basename(param_file)}), "
            "using default model parameters."
        )

    host_address, plecs_path = load_plecs_env()
    server = ensure_plecs_running(host_address, plecs_path)

    try:
        run_experiment(server, full_model_path, sim_params, args.output_dir)
    except Exception as exc:
        print(f"Critical error during execution: {exc}")


if __name__ == "__main__":
    main()
