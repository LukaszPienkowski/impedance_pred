"""Run a single PLECS model simulation via XML-RPC and save results to TSV."""

import argparse
import os
import sys

from src.plecs import connect_plecs, load_kv_file, resolve_plecs_path, run_plecs, save_txt


def main():
    p = argparse.ArgumentParser(description="Run a single PLECS simulation.")
    p.add_argument("--model", default="sieciowy_baza_15kV")
    p.add_argument("--models-dir", default="models")
    p.add_argument("--output-dir", default="data")
    args = p.parse_args()

    model_path = resolve_plecs_path(args.model, args.models_dir)
    if not model_path:
        sys.exit(f"Model not found: {args.model}")

    stem = os.path.splitext(os.path.basename(model_path))[0]
    param_file = f"{os.path.splitext(model_path)[0]}_parameters.txt"
    params = load_kv_file(param_file) if os.path.isfile(param_file) else {}

    t, vals = run_plecs(connect_plecs(), model_path, params=params)
    save_txt(os.path.join(args.output_dir, f"{stem}_result.txt"), t, vals)


if __name__ == "__main__":
    main()
