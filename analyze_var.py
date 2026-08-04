"""
VAR Feature Extraction & Random Forest Model Training Script

Loads simulation sweep data (.h5 or TXT files), applies Park dq0 transformation,
fits a Vector Autoregression (VAR) model for feature extraction, and trains a
Multi-Output Random Forest regressor to predict grid impedance parameters (Lg, Rg).
"""

import os
import argparse
from src.utils import load_and_resample, evaluate_and_save_model

def main() -> None:
    parser = argparse.ArgumentParser(description="Train VAR + Random Forest model on sweep simulation results.")
    parser.add_argument('--model', type=str, default="sieciowy_baza_v1", help="Model name (default: 'sieciowy_baza_v1')")
    parser.add_argument('--data-source', type=str, default=None, help="Custom path to HDF5 sweep file (.h5) or TXT directory")
    args = parser.parse_args()

    model_name = os.path.splitext(os.path.basename(args.model))[0]
    
    if args.data_source:
        data_source = args.data_source
    else:
        h5_path = os.path.join("data", f"{model_name}_sweep.h5")
        if os.path.exists(h5_path):
            data_source = h5_path
        elif os.path.exists(os.path.join("data", "sweep")):
            data_source = os.path.join("data", "sweep")
        else:
            data_source = os.path.join("data", "sweep_results.h5")

    model_dir = "ml_models"
    os.makedirs(model_dir, exist_ok=True)

    model_path = os.path.join(model_dir, f"{model_name}_impedance_model.joblib")
    metrics_path = os.path.join(model_dir, f"{model_name}_metrics.txt")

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
