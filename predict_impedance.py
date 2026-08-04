"""
Impedance Prediction Script

Loads a trained VAR + Random Forest model and predicts grid parameters (Lg, Rg)
from raw simulation result files (.txt) or HDF5 sweep files (.h5).
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
import joblib
from statsmodels.tsa.api import VAR
from scipy.interpolate import interp1d

from src.utils import park_transformation, extract_params, load_sweep_from_h5

def predict(file_path: str, model_path: str = None) -> None:
    """Predicts impedance parameters for a single simulation run or sweep file."""
    if model_path is None:
        model_path = os.path.join("ml_models", "sieciowy_baza_v1_impedance_model.joblib")

    if not os.path.exists(model_path):
        print(f"[ERROR] Model file '{model_path}' not found.")
        return
    
    data = joblib.load(model_path)
    regr = data['regressor']
    scaler = data['scaler']
    max_p = data.get('max_p', 10)
    fs = data.get('fs', 10000)
    dt = 1 / fs

    try:
        lg_true, rg_true = None, None
        if file_path.endswith('.h5') and os.path.exists(file_path):
            sims = load_sweep_from_h5(file_path)
            if not sims:
                print("[ERROR] No simulation data in HDF5 file.")
                return
            df_raw = sims[0]
            lg_true = df_raw['Lg'].iloc[0] if 'Lg' in df_raw.columns else None
            rg_true = df_raw['Rg'].iloc[0] if 'Rg' in df_raw.columns else None
        else:
            lg_true, rg_true = extract_params(file_path)
            df_raw = pd.read_csv(file_path, sep='\t')

        t_end = df_raw['Time'].iloc[-1]
        t_new = np.arange(t_end - 0.1, t_end, dt)
        
        resampled_data = {'Time': t_new}
        for col in ['Signal_1', 'Signal_2', 'Signal_3']:
            f_interp = interp1d(df_raw['Time'], df_raw[col], kind='linear', fill_value="extrapolate")
            resampled_data[col] = f_interp(t_new)
        
        df_res = pd.DataFrame(resampled_data)
        df_dq = park_transformation(df_res)
        
        f_dq = VAR(df_dq[['Vd', 'Vq']]).fit(max_p).params.values.flatten()
        features = f_dq.reshape(1, -1)
        
        X_scaled = scaler.transform(features)
        prediction = regr.predict(X_scaled)[0]
        
        lg_pred, rg_pred = prediction[0], prediction[1]
        
        print("\n--- Prediction Result (DQ Model) ---")
        print(f"Source file: {os.path.basename(file_path)}")
        if lg_true is not None and rg_true is not None:
            print(f"Lg: True = {lg_true:.2e} H, Pred = {lg_pred:.2e} H, Absolute Error = {abs(lg_true-lg_pred):.2e} H")
            print(f"Rg: True = {rg_true:.4f} \u03a9, Pred = {rg_pred:.4f} \u03a9, Absolute Error = {abs(rg_true-rg_pred):.4f} \u03a9")
        else:
            print(f"Predicted Lg: {lg_pred:.2e} H")
            print(f"Predicted Rg: {rg_pred:.4f} \u03a9")
        print("------------------------------------")
        
    except Exception as e:
        print(f"[ERROR] Prediction failed: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict impedance parameters (Lg, Rg) from simulation outputs.")
    parser.add_argument('--model', type=str, default="sieciowy_baza_v1", help="Model name or file path (default: 'sieciowy_baza_v1')")
    parser.add_argument('--file', type=str, default=None, help="Input data file (.txt) or HDF5 sweep file (.h5)")
    args = parser.parse_args()

    model_name = os.path.splitext(os.path.basename(args.model))[0]
    model_path = os.path.join("ml_models", f"{model_name}_impedance_model.joblib")
    if not os.path.exists(model_path):
        model_path = f"{model_name}_impedance_model.joblib"
    if not os.path.exists(model_path):
        model_path = os.path.join("ml_models", "impedance_model.joblib")

    test_file = args.file or os.path.join("data", f"{model_name}_sweep.h5")
    if not os.path.exists(test_file):
        test_file = "data/sweep_results.h5"

    predict(test_file, model_path=model_path)
