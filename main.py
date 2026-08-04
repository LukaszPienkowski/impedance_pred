import os
import argparse
import sys
from dotenv import load_dotenv
from src.utils import ensure_plecs_running, load_params_from_file, run_experiment

# Load environment variables from .env
load_dotenv(override=True)

# --- Configuration ---
HOST_ADDRESS = os.getenv("PLECS_HOST_ADDRESS", "http://localhost:1080/RPC2")
PLECS_PATH = os.getenv("PLECS_PATH")

def resolve_model_path(model_input, models_dir):
    """Resolves model input (name or path) to an absolute .plecs file path."""
    candidates = [
        model_input,
        os.path.join(models_dir, model_input),
        f"{model_input}.plecs",
        os.path.join(models_dir, f"{model_input}.plecs")
    ]
    for candidate in candidates:
        if os.path.isfile(candidate) and candidate.endswith(".plecs"):
            return candidate
    return None

def main():
    parser = argparse.ArgumentParser(description="Process a single PLECS model.")
    parser.add_argument('--model', type=str, default="sieciowy_baza_15kV", help="Name or path of the .plecs model to simulate (default: 'sieciowy_baza_15kV')")
    parser.add_argument('--models-dir', type=str, default="models", help="Path to folder with .plecs models (default: 'models')")
    parser.add_argument('--output-dir', type=str, default="data", help="Path to save results (default: 'data')")
    args = parser.parse_args()

    target_model = resolve_model_path(args.model, args.models_dir)
    if not target_model:
        print(f"Error: .plecs model file not found for: '{args.model}' in '{args.models_dir}'")
        sys.exit(1)

    full_model_path = os.path.abspath(target_model)
    model_filename = os.path.basename(target_model)
    base_name = os.path.splitext(target_model)[0]
    param_file = f"{base_name}_parameters.txt"

    print(f"Selected model: {model_filename}")

    sim_params = {}
    if os.path.isfile(param_file):
        sim_params = load_params_from_file(param_file)
    else:
        print(f"Notice: No parameter file found ({os.path.basename(param_file)}), using default model parameters.")

    # Connect to PLECS (ensures it is running)
    server = ensure_plecs_running(HOST_ADDRESS, PLECS_PATH)

    try:
        run_experiment(server, full_model_path, sim_params, args.output_dir)
    except Exception as e:
        print(f"Critical error during execution: {e}")

if __name__ == "__main__":
    main()
