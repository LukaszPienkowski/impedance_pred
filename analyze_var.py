"""VAR Feature Extraction & Random Forest Model Training Script.

Loads simulation sweep data (.h5 or TXT files), applies Park dq0 transformation,
fits a Vector Autoregression (VAR) model for feature extraction, and trains a
Multi-Output Random Forest regressor to predict grid impedance parameters (Lg, Rg).
"""

from __future__ import annotations

import argparse
import os

from src.config import DEFAULT_DATA_DIR, DEFAULT_ML_MODELS_DIR
from src.features import load_and_resample
from src.models import evaluate_and_save_model


def resolve_data_source(model_name: str, custom_source: str | None) -> str:
    """Resolves sweep data source path for a given model name."""
    if custom_source:
        return custom_source
    h5_path = os.path.join(DEFAULT_DATA_DIR, f"{model_name}_sweep.h5")
    if os.path.exists(h5_path):
        return h5_path
    sweep_dir = os.path.join(DEFAULT_DATA_DIR, "sweep")
    if os.path.exists(sweep_dir):
        return sweep_dir
    return os.path.join(DEFAULT_DATA_DIR, "sweep_results.h5")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train VAR + Random Forest model on sweep simulation results."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="sieciowy_baza_v1",
        help="Model name (default: 'sieciowy_baza_v1')",
    )
    parser.add_argument(
        "--data-source",
        type=str,
        default=None,
        help="Custom path to HDF5 sweep file (.h5) or TXT directory",
    )
    args = parser.parse_args()

    model_name = os.path.splitext(os.path.basename(args.model))[0]
    data_source = resolve_data_source(model_name, args.data_source)

    os.makedirs(DEFAULT_ML_MODELS_DIR, exist_ok=True)
    model_path = os.path.join(DEFAULT_ML_MODELS_DIR, f"{model_name}_impedance_model.joblib")
    metrics_path = os.path.join(DEFAULT_ML_MODELS_DIR, f"{model_name}_metrics.txt")

    print(f"Loading data from: {data_source}")
    print(f"Output model will be saved to: {model_path}")
    print(f"Evaluation metrics will be saved to: {metrics_path}")

    all_sims = load_and_resample(data_source)
    if all_sims:
        evaluate_and_save_model(all_sims, model_path=model_path, metrics_path=metrics_path)
    else:
        print(f"[ERROR] No valid simulation data loaded from {data_source}")


if __name__ == "__main__":
    main()
