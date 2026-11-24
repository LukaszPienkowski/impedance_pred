"""Cross-evaluate trained VAR + RF models across all network sweep datasets."""

import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.ml import eval_saved_model, load_dq_dataset
from src.plecs import NETWORKS


def main():
    rows = []
    for ds_name, ds_info in NETWORKS.items():
        if not os.path.exists(ds_info["data"]):
            continue
        sims = load_dq_dataset(ds_info["data"])
        _, test_idx = train_test_split(np.arange(len(sims)), test_size=0.2, random_state=42)

        for m_name, m_info in NETWORKS.items():
            if not os.path.exists(m_info["model"]):
                continue
            metrics = eval_saved_model(sims, m_info["model"], indices=test_idx if m_name == ds_name else None)
            for target in ("Lg", "Rg"):
                rows.append({"Dataset": ds_name, "Model": m_name, "Target": target, **metrics[target]})

    if not rows:
        print("No evaluation results produced.")
        return

    df = pd.DataFrame(rows)
    out_path = "ml_models/model_comparison_summary.txt"
    os.makedirs("ml_models", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for target in df["Target"].unique():
            sub = df[df["Target"] == target]
            block = f"\n=== Target: {target} ===\n"
            for col in ("RMSE", "MAE", "MAE_PCT_MEAN", "MAE_PCT_RANGE"):
                block += f"\n{col}:\n{sub.pivot(index='Model', columns='Dataset', values=col).to_string()}\n"
            f.write(block)
            print(block)
    print(f"\n[OK] Saved summary to {out_path}")


if __name__ == "__main__":
    main()
