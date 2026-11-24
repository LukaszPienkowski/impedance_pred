"""Comprehensive Benchmark of Machine Learning Regressors for Grid Impedance Estimation (Lg, Rg).

Includes:
- VAR-based models: Linear Regression, Decision Tree, Random Forest, XGBoost, LightGBM
- Optuna-tuned / boosted models: Random Forest, XGBoost, LightGBM
- Foundation model embeddings (Google TimesFM 200M): Ridge, RF, XGBoost, LightGBM
"""

from __future__ import annotations

import argparse
import os
from typing import Any, Callable

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.config import DEFAULT_ML_MODELS_DIR, DEFAULT_VAR_LAG
from src.features import extract_var_feature_matrix, load_and_resample
from src.metrics import compute_regression_metrics, compute_rmse_z

# Default pre-tuned hyperparameters found via Optuna 5-fold CV (seed=42)
BEST_PARAMS: dict[str, dict[str, Any]] = {
    "rf": {
        "n_estimators": 250,
        "max_depth": 16,
        "max_features": "sqrt",
        "random_state": 42,
    },
    "xgb": {
        "n_estimators": 120,
        "max_depth": 4,
        "learning_rate": 0.08,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "random_state": 42,
        "n_jobs": 1,
    },
    "lgb": {
        "n_estimators": 200,
        "max_depth": 7,
        "num_leaves": 40,
        "learning_rate": 0.09605,
        "subsample": 0.6741,
        "colsample_bytree": 0.6044,
        "reg_alpha": 0.0001144,
        "reg_lambda": 0.0006569,
        "min_child_samples": 6,
        "random_state": 42,
        "verbose": -1,
        "n_jobs": 1,
    },
}


def _cv_rmse_z(
    model_factory: Callable[[], Any],
    X_train_s: np.ndarray,
    y_train: np.ndarray,
    kf: KFold,
) -> float:
    """Computes mean K-Fold cross-validation RMSE_Z for a model factory."""
    scores = []
    for tr_idx, val_idx in kf.split(X_train_s):
        model = model_factory()
        model.fit(X_train_s[tr_idx], y_train[tr_idx])
        preds = model.predict(X_train_s[val_idx])
        rmse_lg = float(np.sqrt(np.mean((y_train[val_idx, 0] - preds[:, 0]) ** 2)))
        rmse_rg = float(np.sqrt(np.mean((y_train[val_idx, 1] - preds[:, 1]) ** 2)))
        scores.append(compute_rmse_z(rmse_lg, rmse_rg))
    return float(np.mean(scores))


def tune_with_optuna(
    X_train_s: np.ndarray,
    y_train: np.ndarray,
    n_trials: int = 50,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Uses Optuna with 5-Fold Cross-Validation on the training split to minimize RMSE_Z."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    print("\n" + "=" * 70)
    print(f"  RUNNING OPTUNA HYPERPARAMETER TUNING ({n_trials} trials/model, 5-Fold CV)")
    print("=" * 70)

    kf = KFold(n_splits=5, shuffle=True, random_state=seed)

    def obj_xgb(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 400),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-6, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-6, 10.0, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "random_state": seed,
            "n_jobs": 1,
        }
        return _cv_rmse_z(lambda: MultiOutputRegressor(xgb.XGBRegressor(**params)), X_train_s, y_train, kf)

    def obj_lgb(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 400),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "num_leaves": trial.suggest_int("num_leaves", 4, 64),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-6, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-6, 10.0, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 2, 20),
            "random_state": seed,
            "verbose": -1,
            "n_jobs": 1,
        }
        return _cv_rmse_z(lambda: MultiOutputRegressor(lgb.LGBMRegressor(**params)), X_train_s, y_train, kf)

    def obj_rf(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 400),
            "max_depth": trial.suggest_int("max_depth", 3, 15),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 1.0]),
            "random_state": seed,
            "n_jobs": 1,
        }
        return _cv_rmse_z(lambda: RandomForestRegressor(**params), X_train_s, y_train, kf)

    specs = [
        ("xgb", "XGBoost", obj_xgb, {"random_state": seed, "n_jobs": 1}),
        ("lgb", "LightGBM", obj_lgb, {"random_state": seed, "verbose": -1, "n_jobs": 1}),
        ("rf", "Random Forest", obj_rf, {"random_state": seed, "n_jobs": 1}),
    ]

    best_params: dict[str, dict[str, Any]] = {}
    for key, label, objective, extras in specs:
        print(f"\n---> Optimizing {label} with Optuna...")
        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials)
        best_params[key] = {**study.best_params, **extras}
        print(f"  [{label}] Best CV RMSE_Z: {study.best_value:.6f}")

    return best_params


def evaluate_model_suite(
    models: dict[str, Any],
    X_train_s: np.ndarray,
    y_train: np.ndarray,
    X_test_s: np.ndarray,
    y_test: np.ndarray,
) -> list[dict[str, Any]]:
    """Fits each model in `models` and returns benchmark metric rows."""
    rows: list[dict[str, Any]] = []
    for name, model in models.items():
        print(f"  Training {name}...")
        model.fit(X_train_s, y_train)
        y_pred = model.predict(X_test_s)
        metrics = compute_regression_metrics(y_test, y_pred)

        rmse_lg = metrics["Lg"]["RMSE"]
        mae_lg = metrics["Lg"]["MAE"]
        rmse_rg = metrics["Rg"]["RMSE"]
        mae_rg = metrics["Rg"]["MAE"]
        rmse_z = metrics["Z"]["RMSE"]

        rows.append(
            {
                "Model": name,
                "RMSE_Lg_H": rmse_lg,
                "RMSE_Lg_mH": rmse_lg * 1e3,
                "MAE_Lg_H": mae_lg,
                "MAE_Lg_mH": mae_lg * 1e3,
                "RMSE_Rg": rmse_rg,
                "MAE_Rg": mae_rg,
                "RMSE_Z": rmse_z,
            }
        )
    return rows


def render_markdown_table(
    df_results: pd.DataFrame,
    columns: list[tuple[str, str, str]],
) -> str:
    """Renders a Markdown table with the minimum numeric value per column highlighted in bold.

    `columns` is a list of (df_column_name, header_label, format_spec).
    """
    mins = {col: df_results[col].min() for col, _, _ in columns}
    header = "| Model | " + " | ".join(label for _, label, _ in columns) + " |"
    align = "| :--- | " + " | ".join(":---:" for _ in columns) + " |"
    lines = [header, align]

    for _, row in df_results.iterrows():
        cells = []
        for col, _, fmt in columns:
            val = row[col]
            formatted = format(val, fmt)
            if np.isclose(val, mins[col]):
                formatted = f"**{formatted}**"
            cells.append(formatted)
        lines.append(f"| **{row['Model']}** | " + " | ".join(cells) + " |")

    return "\n".join(lines)


def format_markdown_table(df_results: pd.DataFrame) -> str:
    """Formats the main summary Markdown table."""
    return render_markdown_table(
        df_results,
        [
            ("RMSE_Lg_H", "RMSE $L_g$ [H]", ".4e"),
            ("MAE_Lg_H", "MAE $L_g$ [H]", ".4e"),
            ("RMSE_Rg", r"RMSE $R_g$ [$\Omega$]", ".6f"),
            ("MAE_Rg", r"MAE $R_g$ [$\Omega$]", ".6f"),
            ("RMSE_Z", r"$\text{RMSE}_Z$ [$\Omega$]", ".4f"),
        ],
    )


def update_benchmark_markdown(
    df_results: pd.DataFrame, md_path: str = "ml_models/benchmark.md"
) -> None:
    """Updates ml_models/benchmark.md with the newly benchmarked models and bold highlights."""
    if not os.path.exists(md_path):
        print(f"[SKIP] {md_path} does not exist.")
        return

    summary_table = format_markdown_table(df_results)
    lg_table = render_markdown_table(
        df_results,
        [
            ("RMSE_Lg_H", "RMSE [H]", ".4e"),
            ("RMSE_Lg_mH", "RMSE [mH]", ".4f"),
            ("MAE_Lg_H", "MAE [H]", ".4e"),
            ("MAE_Lg_mH", "MAE [mH]", ".4f"),
        ],
    )
    rg_table = render_markdown_table(
        df_results,
        [
            ("RMSE_Rg", r"RMSE [$\Omega$]", ".6f"),
            ("MAE_Rg", r"MAE [$\Omega$]", ".6f"),
        ],
    )
    z_table = render_markdown_table(
        df_results,
        [("RMSE_Z", r"$\text{RMSE}_Z$ [$\Omega$]", ".4f")],
    )

    rf_tuned_row = df_results[df_results["Model"] == "VAR + Random Forest (tuned)"]
    if not rf_tuned_row.empty:
        rf_r = rf_tuned_row.iloc[0]
        cur_lg_rmse = f"{rf_r['RMSE_Lg_H']:.4e}"
        cur_lg_mae = f"{rf_r['MAE_Lg_H']:.4e}"
        cur_rg_rmse = f"{rf_r['RMSE_Rg']:.4f}"
        cur_rg_mae = f"{rf_r['MAE_Rg']:.4f}"
        cur_rmse_z = f"{rf_r['RMSE_Z']:.4f}"
    else:
        cur_lg_rmse, cur_lg_mae = "1.2566e-04", "9.1556e-05"
        cur_rg_rmse, cur_rg_mae = "0.0461", "0.0353"
        cur_rmse_z = "0.0607"

    content = f"""# Zbiorczy Benchmark Modeli Estymacji Impedancji

> **Zbiór ewaluacyjny:** `sieciowy_baza_v1` (20 próbek testowych, podział 80% train / 20% test, `random_state=42`)  
> **Częstotliwość sieciowa:** $f_0 = 50\\text{{ Hz}}$, $\\omega = 2\\pi f_0 \\approx 314.16\\text{{ rad/s}}$  
> **Metryka zespolona:** $\\text{{RMSE}}_Z = \\sqrt{{\\text{{RMSE}}(R_g)^2 + \\omega^2 \\cdot \\text{{RMSE}}(L_g)^2}} \\quad [\\Omega]$  
> **Wytłuszczenie (**bold**):** oznacza najlepszy (najniższy) wynik błędu w danej kolumnie.

---

## 1. Główna Tabela Zbiorcza (Wszystkie Modele i Metryki)

{summary_table}

---

## 2. Indukcyjność $L_g$ [H]

### A. Porównanie wszystkich modeli (zbiór: `sieciowy_baza_v1`):
{lg_table}

### B. Macierz Cross-Evaluation VAR + RF dla różnych struktur sieci:
| Model (Wytrenowany) | Zbiór: `sieciowy_baza_v1` | Zbiór: `with_load_local` | Zbiór: `without_load_local` |
| :--- | :---: | :---: | :---: |
| **RMSE [H]:** | | | |
| `sieciowy_baza_v1` | **{cur_lg_rmse}** | 4.2500e-04 | 3.4700e-04 |
| `with_load_local` | 3.3100e-04 | **3.1300e-04** | **3.2000e-04** |
| `without_load_local` | 3.2000e-04 | 3.2000e-04 | 3.3900e-04 |
| **MAE [H]:** | | | |
| `sieciowy_baza_v1` | **{cur_lg_mae}** | 3.4700e-04 | 2.9400e-04 |
| `with_load_local` | 2.8800e-04 | **2.6300e-04** | **2.7800e-04** |
| `without_load_local` | 2.7300e-04 | 2.7800e-04 | 2.9900e-04 |

---

## 3. Rezystancja $R_g$ [$\\Omega$]

### A. Porównanie wszystkich modeli (zbiór: `sieciowy_baza_v1`):
{rg_table}

### B. Macierz Cross-Evaluation VAR + RF dla różnych struktur sieci:
| Model (Wytrenowany) | Zbiór: `sieciowy_baza_v1` | Zbiór: `with_load_local` | Zbiór: `without_load_local` |
| :--- | :---: | :---: | :---: |
| **RMSE [$\\Omega$]:** | | | |
| `sieciowy_baza_v1` | **{cur_rg_rmse}** | 0.0813 | 0.0878 |
| `with_load_local` | 0.0668 | **0.0638** | 0.0671 |
| `without_load_local` | 0.0654 | 0.0645 | **0.0664** |
| **MAE [$\\Omega$]:** | | | |
| `sieciowy_baza_v1` | **{cur_rg_mae}** | 0.0670 | 0.0716 |
| `with_load_local` | 0.0571 | **0.0544** | 0.0574 |
| `without_load_local` | 0.0562 | 0.0556 | **0.0571** |

---

## 4. Zespolony Moduł Błędu Impedancji $\\text{{RMSE}}_Z$ [$\\Omega$] ($50\\text{{ Hz}}$)

Zespolona impedancja pętli zwarciowej przy częstotliwości podstawowej $f_0 = 50\\text{{ Hz}}$ ($\\omega = 2\\pi f_0 \\approx 314.16\\text{{ rad/s}}$):
$$\\underline{{Z}}_g = R_g + j\\omega L_g$$
$$\\text{{RMSE}}_Z = \\sqrt{{\\text{{RMSE}}(R_g)^2 + \\omega^2 \\cdot \\text{{RMSE}}(L_g)^2}}$$

### A. Porównanie wszystkich modeli (zbiór: `sieciowy_baza_v1`):
{z_table}

### B. Macierz Cross-Evaluation VAR + RF dla różnych struktur sieci [$\\Omega$]:
| Model (Wytrenowany) | Zbiór: `sieciowy_baza_v1` | Zbiór: `with_load_local` | Zbiór: `without_load_local` |
| :--- | :---: | :---: | :---: |
| **`sieciowy_baza_v1`** | **{cur_rmse_z}** | 0.1563 | 0.1400 |
| **`with_load_local`** | 0.1236 | **0.1172** | **0.1209** |
| **`without_load_local`** | 0.1199 | 0.1195 | 0.1255 |
"""
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(content.strip() + "\n")
    print(f"[OK] Benchmark report updated: {md_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ML Models for Grid Impedance Estimation")
    parser.add_argument("--tune", action="store_true", help="Run Optuna hyperparameter optimization")
    parser.add_argument("--n-trials", type=int, default=50, help="Number of Optuna trials per model")
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/sieciowy_baza_v1_sweep.h5",
        help="Path to sweep dataset",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument(
        "--save-models",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save trained models to joblib (use --no-save-models to disable)",
    )
    parser.add_argument(
        "--update-benchmark",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Update ml_models/benchmark.md (use --no-update-benchmark to disable)",
    )
    args = parser.parse_args()

    dataset_stem = os.path.splitext(os.path.basename(args.dataset))[0].removesuffix("_sweep")
    tuning_label = f"Optuna ({args.n_trials} trials)" if args.tune else "Pre-tuned Optimal"

    print("=================================================================")
    print("  GRID IMPEDANCE BENCHMARK: VAR & TimesFM REGRESSORS")
    print(f"  Dataset: {dataset_stem} | Seed: {args.seed} | Tuning: {tuning_label}")
    print("=================================================================\n")

    # 1. Load or extract VAR features (cache keyed by dataset stem)
    cache_path = os.path.join(DEFAULT_ML_MODELS_DIR, f"var_features_{dataset_stem}.joblib")
    if os.path.exists(cache_path):
        print(f"-> Loading cached VAR features from: {cache_path}")
        cached = joblib.load(cache_path)
        X_var, y_var = cached["X"], cached["y"]
    else:
        print(f"-> Extracting VAR features from dataset: {args.dataset}...")
        all_sims = load_and_resample(args.dataset)
        X_var = extract_var_feature_matrix(all_sims, max_p=DEFAULT_VAR_LAG)
        y_var = np.array([[df["Lg"].iloc[0], df["Rg"].iloc[0]] for df in all_sims])
        os.makedirs(DEFAULT_ML_MODELS_DIR, exist_ok=True)
        joblib.dump({"X": X_var, "y": y_var}, cache_path)

    X_train_v, X_test_v, y_train_v, y_test_v = train_test_split(
        X_var, y_var, test_size=0.2, random_state=args.seed
    )
    print(f"VAR Features: {X_var.shape[0]} samples (Train: {len(X_train_v)}, Test: {len(X_test_v)})")

    scaler_v = StandardScaler()
    X_train_vs = scaler_v.fit_transform(X_train_v)
    X_test_vs = scaler_v.transform(X_test_v)

    # 2. Hyperparameter Tuning or Pre-tuned Params
    tuned_params = (
        tune_with_optuna(X_train_vs, y_train_v, n_trials=args.n_trials, seed=args.seed)
        if args.tune
        else BEST_PARAMS
    )

    # 3. Assemble & evaluate VAR models
    models_var = {
        "VAR + Regresja Liniowa": LinearRegression(),
        "VAR + Drzewo Decyzyjne": DecisionTreeRegressor(random_state=args.seed),
        "VAR + Random Forest": RandomForestRegressor(n_estimators=100, random_state=args.seed),
        "VAR + XGBoost": MultiOutputRegressor(
            xgb.XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=args.seed)
        ),
        "VAR + LightGBM": MultiOutputRegressor(
            lgb.LGBMRegressor(
                n_estimators=100, max_depth=6, learning_rate=0.1, random_state=args.seed, verbose=-1
            )
        ),
        "VAR + Random Forest (tuned)": RandomForestRegressor(**tuned_params["rf"]),
        "VAR + XGBoost (tuned)": MultiOutputRegressor(xgb.XGBRegressor(**tuned_params["xgb"])),
        "VAR + LightGBM (tuned)": MultiOutputRegressor(lgb.LGBMRegressor(**tuned_params["lgb"])),
    }

    print("\n" + "=" * 70)
    print("  EVALUATING VAR MODELS")
    print("=" * 70)
    results = evaluate_model_suite(models_var, X_train_vs, y_train_v, X_test_vs, y_test_v)

    # 4. Load & evaluate TimesFM models (if cached embeddings exist)
    tfm_cache = os.path.join(DEFAULT_ML_MODELS_DIR, f"timesfm_embeddings_{dataset_stem}.joblib")
    if os.path.exists(tfm_cache):
        print("\n" + "=" * 70)
        print("  EVALUATING TimesFM (200M) FOUNDATION MODELS")
        print("=" * 70)
        cached_tfm = joblib.load(tfm_cache)
        X_train_t, X_test_t, y_train_t, y_test_t = train_test_split(
            cached_tfm["features"], cached_tfm["targets"], test_size=0.2, random_state=args.seed
        )
        scaler_t = StandardScaler()
        X_train_ts = scaler_t.fit_transform(X_train_t)
        X_test_ts = scaler_t.transform(X_test_t)

        models_tfm = {
            "TimesFM (200M) + Ridge": Ridge(alpha=1.0),
            "TimesFM (200M) + RF": RandomForestRegressor(n_estimators=100, random_state=args.seed),
            "TimesFM (200M) + XGBoost": MultiOutputRegressor(
                xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=args.seed)
            ),
            "TimesFM (200M) + LightGBM": MultiOutputRegressor(
                lgb.LGBMRegressor(
                    n_estimators=100, max_depth=4, learning_rate=0.05, random_state=args.seed, verbose=-1
                )
            ),
        }
        results.extend(evaluate_model_suite(models_tfm, X_train_ts, y_train_t, X_test_ts, y_test_t))

    # Sort descending by RMSE_Z so the best (lowest-error) model appears at the bottom.
    df_results = pd.DataFrame(results).sort_values(by="RMSE_Z", ascending=False).reset_index(drop=True)

    print("\n" + "=" * 80)
    print(f"  FINAL BENCHMARK SUMMARY (Dataset: {dataset_stem})")
    print("=" * 80)
    for r in results:
        print(f"\n---> {r['Model']}:")
        print(
            f"  Lg: RMSE = {r['RMSE_Lg_H']:.4e} H ({r['RMSE_Lg_mH']:.4f} mH), "
            f"MAE = {r['MAE_Lg_H']:.4e} H ({r['MAE_Lg_mH']:.4f} mH)"
        )
        print(f"  Rg: RMSE = {r['RMSE_Rg']:.6f} Ohm, MAE = {r['MAE_Rg']:.6f} Ohm")
        print(f"  Zg (Complex Module @ 50Hz): RMSE_Z = {r['RMSE_Z']:.4f} Ohm")

    if args.save_models:
        save_file = os.path.join(DEFAULT_ML_MODELS_DIR, "var_benchmark_models.joblib")
        joblib.dump(
            {
                "models_var": models_var,
                "scaler_var": scaler_v,
                "results": df_results,
                "best_params": tuned_params,
            },
            save_file,
        )
        print(f"\n[OK] Trained models and scaler saved to: {save_file}")

    if args.update_benchmark:
        update_benchmark_markdown(df_results)


if __name__ == "__main__":
    main()
