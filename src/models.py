"""ML model loading, training, inference, and evaluation for impedance estimation."""

from __future__ import annotations

import os
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

from src.config import (
    AVAILABLE_PLECS_MODELS,
    DEFAULT_FS,
    DEFAULT_ML_MODELS_DIR,
    DEFAULT_VAR_LAG,
    ML_MODEL_ALIASES,
    TARGET_COLUMNS,
    resolve_plecs_model,
)
from src.features import extract_var_feature_matrix
from src.metrics import compute_regression_metrics


def load_ml_models_dict(
    ml_model_arg: str,
    trained_on: str = "sieciowy_baza_v1",
) -> tuple[dict[str, tuple[Any, Any]], str]:
    """Loads {display_name: (model, scaler)} for the requested model selector and training network."""
    trained_on_key, net_info = resolve_plecs_model(trained_on)
    clean_arg = ml_model_arg.strip().lower()

    # 1. Direct .joblib file path
    if os.path.isfile(ml_model_arg) and ml_model_arg.endswith(".joblib"):
        data = joblib.load(ml_model_arg)
        regr = data.get("regressor") or data.get("model")
        scaler = data.get("scaler")
        name = os.path.splitext(os.path.basename(ml_model_arg))[0]
        return {name: (regr, scaler)}, trained_on_key

    # 2. Resolve model bundle path from registry
    if net_info and net_info.get("benchmark_models"):
        model_file = net_info["benchmark_models"]
    elif net_info and net_info.get("model"):
        model_file = net_info["model"]
    else:
        model_file = os.path.join(DEFAULT_ML_MODELS_DIR, f"{trained_on_key}_impedance_model.joblib")

    if not os.path.exists(model_file):
        raise FileNotFoundError(
            f"Nie znaleziono zapisanego modelu dla sieci '{trained_on}': {model_file}"
        )

    data = joblib.load(model_file)
    available_models = data.get("models_var", {})
    scaler = data.get("scaler_var") or data.get("scaler")

    # Single-model file format (from analyze_var.py)
    if not available_models and ("regressor" in data or "model" in data):
        model = data.get("regressor") or data.get("model")
        return {f"Random Forest ({trained_on_key})": (model, scaler)}, trained_on_key

    if clean_arg in ("best", "najlepszy"):
        best_name = ML_MODEL_ALIASES["best"]
        if best_name in available_models:
            return {best_name: (available_models[best_name], scaler)}, trained_on_key
        first_key = next(iter(available_models))
        return {first_key: (available_models[first_key], scaler)}, trained_on_key

    if clean_arg == "all":
        return {name: (m, scaler) for name, m in available_models.items()}, trained_on_key

    resolved_name = ML_MODEL_ALIASES.get(clean_arg)
    if resolved_name and resolved_name in available_models:
        return {resolved_name: (available_models[resolved_name], scaler)}, trained_on_key

    for name, m in available_models.items():
        if clean_arg == name.lower():
            return {name: (m, scaler)}, trained_on_key

    raise ValueError(
        f"Nieznany model ML '{ml_model_arg}'. Dostępne: 'best', 'all', "
        f"{list(ML_MODEL_ALIASES.keys())} lub plik .joblib."
    )


def predict_impedance_values(
    features: np.ndarray,
    model: Any,
    scaler: Any = None,
) -> tuple[float, float]:
    """Scales features (if scaler provided) and predicts (Lg [H], Rg [Ohm])."""
    x_scaled = scaler.transform(features) if scaler is not None else features
    pred = model.predict(x_scaled)[0]
    return float(pred[0]), float(pred[1])


def evaluate_and_save_model(
    all_sims: list[pd.DataFrame],
    model_path: str = "ml_models/impedance_model.joblib",
    metrics_path: str | None = None,
    max_p: int = DEFAULT_VAR_LAG,
    fs: int = DEFAULT_FS,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, dict[str, float]]:
    """Trains a VAR + MultiOutput RandomForest model on dq signals, saves artifact and metrics."""
    print("\n--- Training DQ Model ---")
    target_cols = list(TARGET_COLUMNS)

    X = extract_var_feature_matrix(all_sims, max_p=max_p)
    y = np.array([[df[c].iloc[0] for c in target_cols] for df in all_sims], dtype=np.float64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    regr = MultiOutputRegressor(RandomForestRegressor(n_estimators=250, random_state=random_state))
    regr.fit(X_train_s, y_train)
    y_pred = regr.predict(X_test_s)

    all_metrics = compute_regression_metrics(y_test, y_pred, target_cols=target_cols)
    metrics = {k: all_metrics[k] for k in target_cols}

    print(f"\nDQ Model Evaluation Results (Targets: {', '.join(target_cols)}):")
    for name, m in metrics.items():
        print(
            f"{name}: RMSE = {m['RMSE']:.4e}, MAE = {m['MAE']:.4e}, "
            f"MAE% (mean) = {m['MAE_PCT_MEAN']:.2f}%, MAE% (range) = {m['MAE_PCT_RANGE']:.2f}%"
        )

    model_dir = os.path.dirname(os.path.abspath(model_path))
    if model_dir:
        os.makedirs(model_dir, exist_ok=True)

    joblib.dump(
        {
            "regressor": regr,
            "scaler": scaler,
            "max_p": max_p,
            "fs": fs,
            "target_cols": target_cols,
        },
        model_path,
    )
    print(f"\n[OK] DQ Model saved to '{model_path}'")

    if metrics_path is None:
        metrics_path = f"{os.path.splitext(model_path)[0]}_metrics.txt"

    metrics_dir = os.path.dirname(os.path.abspath(metrics_path))
    if metrics_dir:
        os.makedirs(metrics_dir, exist_ok=True)

    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("=== DQ Model Evaluation Metrics ===\n")
        f.write(f"Model File: {os.path.basename(model_path)}\n")
        f.write(f"Total Samples: {len(all_sims)}\n")
        f.write(f"Train/Test Split: {int((1 - test_size) * 100)}% / {int(test_size * 100)}%\n")
        f.write(f"VAR Max Lag (max_p): {max_p}\n\n")
        for name, m in metrics.items():
            f.write(f"{name}:\n")
            f.write(f"  RMSE          : {m['RMSE']:.6e}\n")
            f.write(f"  MAE           : {m['MAE']:.6e}\n")
            f.write(f"  MAE% (mean)   : {m['MAE_PCT_MEAN']:.2f}%\n")
            f.write(f"  MAE% (range)  : {m['MAE_PCT_RANGE']:.2f}%\n\n")

    print(f"[OK] Evaluation metrics saved to '{metrics_path}'")
    return metrics


def evaluate_pretrained_model(
    all_sims: list[pd.DataFrame],
    model_path: str = "ml_models/impedance_model.joblib",
    eval_indices: Sequence[int] | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluates a pre-trained joblib model on `all_sims` and returns per-target metrics."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    data = joblib.load(model_path)
    regr = data["regressor"]
    scaler = data["scaler"]
    max_p = data.get("max_p", DEFAULT_VAR_LAG)

    model_target_cols = list(data.get("target_cols", TARGET_COLUMNS))
    if len(model_target_cols) != getattr(regr, "n_outputs_", len(model_target_cols)):
        model_target_cols = list(TARGET_COLUMNS)

    sims_to_eval = [all_sims[i] for i in eval_indices] if eval_indices is not None else all_sims
    present_cols = [c for c in model_target_cols if c in sims_to_eval[0].columns]
    if not present_cols:
        raise ValueError(
            f"None of model target columns {model_target_cols} found in dataset columns: "
            f"{list(sims_to_eval[0].columns)}"
        )

    X = extract_var_feature_matrix(sims_to_eval, max_p=max_p)
    y_pred = regr.predict(scaler.transform(X))
    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(-1, 1)

    col_indices = [model_target_cols.index(c) for c in present_cols]
    y_true = np.array([[df[c].iloc[0] for c in present_cols] for df in sims_to_eval], dtype=np.float64)
    y_pred_present = y_pred[:, col_indices]

    all_metrics = compute_regression_metrics(y_true, y_pred_present, target_cols=present_cols)
    metrics = {c: all_metrics[c] for c in present_cols}

    print(
        f"\nEvaluating Pretrained Model ({os.path.basename(model_path)}) "
        f"on Dataset ({len(sims_to_eval)} samples):"
    )
    for name, m in metrics.items():
        print(
            f"  {name}: RMSE = {m['RMSE']:.4e}, MAE = {m['MAE']:.4e}, "
            f"MAE% (mean) = {m['MAE_PCT_MEAN']:.2f}%, MAE% (range) = {m['MAE_PCT_RANGE']:.2f}%"
        )

    return metrics
