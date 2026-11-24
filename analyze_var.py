"""Train a VAR + Random Forest impedance model on a PLECS sweep dataset."""

import argparse
import os

from src.ml import load_dq_dataset, train_and_save_rf


def main():
    p = argparse.ArgumentParser(description="Train VAR + Random Forest model.")
    p.add_argument("--model", default="sieciowy_baza_v1")
    p.add_argument("--data-source", default=None)
    args = p.parse_args()

    name = os.path.splitext(os.path.basename(args.model))[0]
    source = args.data_source or f"data/{name}_sweep.h5"
    if not os.path.exists(source):
        source = "data/sweep" if os.path.exists("data/sweep") else "data/sweep_results.h5"

    sims = load_dq_dataset(source)
    if not sims:
        raise SystemExit(f"No simulation data found in {source}")

    train_and_save_rf(sims, f"ml_models/{name}_impedance_model.joblib", f"ml_models/{name}_metrics.txt")


if __name__ == "__main__":
    main()
