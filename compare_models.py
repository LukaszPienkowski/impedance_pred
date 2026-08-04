"""
Model Cross-Evaluation and Comparison Script

Cross-evaluates trained VAR + Random Forest models on all dataset sweeps.
Outputs plain text summary matrices for RMSE, MAE, and MAE % metrics.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from src.utils import load_and_resample, evaluate_pretrained_model

DATASETS = {
    'sieciowy_baza_v1': 'data/sieciowy_baza_v1_sweep.h5',
    'with_load_local': 'data/sieciowy_baza_15kV_with_load_local_sweep.h5',
    'without_load_local': 'data/sieciowy_baza_15kV_without_load_local_sweep.h5'
}

MODELS = {
    'sieciowy_baza_v1': 'ml_models/sieciowy_baza_v1_impedance_model.joblib',
    'with_load_local': 'ml_models/sieciowy_baza_15kV_with_load_local_impedance_model.joblib',
    'without_load_local': 'ml_models/sieciowy_baza_15kV_without_load_local_impedance_model.joblib'
}

def main() -> None:
    print("=========================================================")
    print("  MODEL CROSS-EVALUATION & COMPARISON SUMMARY")
    print("=========================================================\n")

    results = []

    for ds_name, ds_path in DATASETS.items():
        if not os.path.exists(ds_path):
            print(f"[SKIP] Dataset file not found: {ds_path}")
            continue

        print(f"\n---> Loading Dataset: {ds_name} ({ds_path})")
        all_sims = load_and_resample(ds_path)
        if not all_sims:
            print(f"[WARNING] Could not load simulations for {ds_name}")
            continue

        _, test_idx = train_test_split(np.arange(len(all_sims)), test_size=0.2, random_state=42)

        for model_name, model_path in MODELS.items():
            if not os.path.exists(model_path):
                print(f"[SKIP] Model file not found: {model_path}")
                continue

            try:
                # Use test split if evaluating model on its own dataset
                eval_idx = test_idx if model_name == ds_name else None
                metrics = evaluate_pretrained_model(all_sims, model_path=model_path, eval_indices=eval_idx)
                
                for param, vals in metrics.items():
                    results.append({
                        'Dataset': ds_name,
                        'Model': model_name,
                        'Target': param,
                        'RMSE': vals['RMSE'],
                        'MAE': vals['MAE'],
                        'MAE_pct_mean': vals['MAE_PCT_MEAN'],
                        'MAE_pct_range': vals['MAE_PCT_RANGE']
                    })
            except Exception as e:
                print(f"[ERROR] Evaluating {model_name} on {ds_name} failed: {e}")

    if not results:
        print("\nNo evaluation results produced.")
        return

    df_res = pd.DataFrame(results)
    summary_file = os.path.join("ml_models", "model_comparison_summary.txt")

    with open(summary_file, 'w', encoding='utf-8') as f:
        header = "=== MODEL EVALUATION COMPARISON SUMMARY ==="
        f.write(header + "\n\n")
        print(f"\n\n{header}\n")

        for target in df_res['Target'].unique():
            df_target = df_res[df_res['Target'] == target]
            
            p_header = f"==================== Target Parameter: {target} ===================="
            f.write(p_header + "\n")
            print(p_header)

            pivot_rmse = df_target.pivot(index='Model', columns='Dataset', values='RMSE')
            pivot_mae = df_target.pivot(index='Model', columns='Dataset', values='MAE')
            pivot_mae_mean = df_target.pivot(index='Model', columns='Dataset', values='MAE_pct_mean')
            pivot_mae_range = df_target.pivot(index='Model', columns='Dataset', values='MAE_pct_range')

            f.write("\n1. RMSE Matrix:\n" + pivot_rmse.to_string() + "\n\n")
            f.write("2. MAE Matrix:\n" + pivot_mae.to_string() + "\n\n")
            f.write("3. MAE % (Relative to Mean) Matrix:\n" + pivot_mae_mean.to_string() + "\n\n")
            f.write("4. MAE % (Relative to Parameter Range) Matrix:\n" + pivot_mae_range.to_string() + "\n\n")

            print("\n1. RMSE Matrix:")
            print(pivot_rmse.to_string() + "\n")
            print("2. MAE Matrix:")
            print(pivot_mae.to_string() + "\n")
            print("3. MAE % (Relative to Mean):")
            print(pivot_mae_mean.to_string() + "\n")
            print("4. MAE % (Relative to Range):")
            print(pivot_mae_range.to_string() + "\n")

    print(f"\n[OK] Full comparison summary saved to: {summary_file}")

if __name__ == "__main__":
    main()
