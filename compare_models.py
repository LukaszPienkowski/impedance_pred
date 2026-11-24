"""Model Cross-Evaluation and Comparison Script.

Cross-evaluates trained VAR + Random Forest models on all dataset sweeps.
Outputs plain text summary matrices for RMSE, MAE, and MAE % metrics.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import AVAILABLE_PLECS_MODELS, DEFAULT_ML_MODELS_DIR
from src.features import load_and_resample
from src.models import evaluate_pretrained_model

DATASETS: dict[str, str] = {
    key: info["data"]
    for key, info in AVAILABLE_PLECS_MODELS.items()
    if info.get("data")
}

MODELS: dict[str, str] = {
    key: info["model"]
    for key, info in AVAILABLE_PLECS_MODELS.items()
    if info.get("model")
}


def write_comparison_summary(df_res: pd.DataFrame, summary_file: str) -> None:
    """Formats and writes cross-evaluation pivot matrices to disk and stdout."""
    os.makedirs(os.path.dirname(os.path.abspath(summary_file)), exist_ok=True)
    header = "=== MODEL EVALUATION COMPARISON SUMMARY ==="

    sections = [
        ("1. RMSE Matrix", "RMSE"),
        ("2. MAE Matrix", "MAE"),
        ("3. MAE % (Relative to Mean) Matrix", "MAE_pct_mean"),
        ("4. MAE % (Relative to Parameter Range) Matrix", "MAE_pct_range"),
    ]

    with open(summary_file, "w", encoding="utf-8") as f:
        f.write(header + "\n\n")
        print(f"\n\n{header}\n")

        for target in df_res["Target"].unique():
            df_target = df_res[df_res["Target"] == target]
            p_header = f"==================== Target Parameter: {target} ===================="
            f.write(p_header + "\n")
            print(p_header)

            for title, col in sections:
                pivot = df_target.pivot(index="Model", columns="Dataset", values=col)
                block = f"\n{title}:\n{pivot.to_string()}\n"
                f.write(block + "\n")
                print(block)


def main() -> None:
    print("=========================================================")
    print("  MODEL CROSS-EVALUATION & COMPARISON SUMMARY")
    print("=========================================================\n")

    results: list[dict[str, object]] = []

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
                # Use test split only when evaluating a model on its own training dataset.
                eval_idx = test_idx if model_name == ds_name else None
                metrics = evaluate_pretrained_model(
                    all_sims, model_path=model_path, eval_indices=eval_idx
                )
                for param, vals in metrics.items():
                    results.append(
                        {
                            "Dataset": ds_name,
                            "Model": model_name,
                            "Target": param,
                            "RMSE": vals["RMSE"],
                            "MAE": vals["MAE"],
                            "MAE_pct_mean": vals["MAE_PCT_MEAN"],
                            "MAE_pct_range": vals["MAE_PCT_RANGE"],
                        }
                    )
            except Exception as exc:
                print(f"[ERROR] Evaluating {model_name} on {ds_name} failed: {exc}")

    if not results:
        print("\nNo evaluation results produced.")
        return

    df_res = pd.DataFrame(results)
    summary_file = os.path.join(DEFAULT_ML_MODELS_DIR, "model_comparison_summary.txt")
    write_comparison_summary(df_res, summary_file)
    print(f"\n[OK] Full comparison summary saved to: {summary_file}")


if __name__ == "__main__":
    main()
