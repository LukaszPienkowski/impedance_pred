"""Benchmark VAR and TimesFM regressors for grid impedance estimation (Lg, Rg)."""

import argparse
import os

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

from src.ml import eval_metrics, load_dq_dataset, rmse_z, var_matrix

BEST_PARAMS = {
    "rf": dict(n_estimators=250, max_depth=16, max_features="sqrt", random_state=42),
    "xgb": dict(n_estimators=120, max_depth=4, learning_rate=0.08, subsample=0.8, colsample_bytree=0.7, random_state=42, n_jobs=1),
    "lgb": dict(n_estimators=200, max_depth=7, num_leaves=40, learning_rate=0.09605, subsample=0.6741, colsample_bytree=0.6044, reg_alpha=0.0001144, reg_lambda=0.0006569, min_child_samples=6, random_state=42, verbose=-1, n_jobs=1),
}


def cv_score(make_model, X, y, kf):
    scores = []
    for tr, va in kf.split(X):
        m = make_model()
        m.fit(X[tr], y[tr])
        p = m.predict(X[va])
        scores.append(rmse_z(np.sqrt(np.mean((y[va, 0] - p[:, 0]) ** 2)), np.sqrt(np.mean((y[va, 1] - p[:, 1]) ** 2))))
    return float(np.mean(scores))


def tune_models(X, y, n_trials=50, seed=42):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)

    def run_study(obj, extra):
        s = optuna.create_study(direction="minimize")
        s.optimize(obj, n_trials=n_trials)
        return {**s.best_params, **extra}

    xgb_p = run_study(
        lambda t: cv_score(lambda: MultiOutputRegressor(xgb.XGBRegressor(
            n_estimators=t.suggest_int("n_estimators", 50, 400), max_depth=t.suggest_int("max_depth", 2, 8),
            learning_rate=t.suggest_float("learning_rate", 0.01, 0.3, log=True), subsample=t.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0), reg_alpha=t.suggest_float("reg_alpha", 1e-6, 10.0, log=True),
            reg_lambda=t.suggest_float("reg_lambda", 1e-6, 10.0, log=True), min_child_weight=t.suggest_int("min_child_weight", 1, 10),
            random_state=seed, n_jobs=1,
        )), X, y, kf),
        dict(random_state=seed, n_jobs=1),
    )
    lgb_p = run_study(
        lambda t: cv_score(lambda: MultiOutputRegressor(lgb.LGBMRegressor(
            n_estimators=t.suggest_int("n_estimators", 50, 400), max_depth=t.suggest_int("max_depth", 2, 8),
            num_leaves=t.suggest_int("num_leaves", 4, 64), learning_rate=t.suggest_float("learning_rate", 0.01, 0.3, log=True),
            subsample=t.suggest_float("subsample", 0.5, 1.0), colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_alpha=t.suggest_float("reg_alpha", 1e-6, 10.0, log=True), reg_lambda=t.suggest_float("reg_lambda", 1e-6, 10.0, log=True),
            min_child_samples=t.suggest_int("min_child_samples", 2, 20), random_state=seed, verbose=-1, n_jobs=1,
        )), X, y, kf),
        dict(random_state=seed, verbose=-1, n_jobs=1),
    )
    rf_p = run_study(
        lambda t: cv_score(lambda: RandomForestRegressor(
            n_estimators=t.suggest_int("n_estimators", 50, 400), max_depth=t.suggest_int("max_depth", 3, 15),
            min_samples_split=t.suggest_int("min_samples_split", 2, 10), min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 5),
            max_features=t.suggest_categorical("max_features", ["sqrt", "log2", 1.0]), random_state=seed, n_jobs=1,
        ), X, y, kf),
        dict(random_state=seed, n_jobs=1),
    )
    return {"xgb": xgb_p, "lgb": lgb_p, "rf": rf_p}


def evaluate_suite(models, X_tr, y_tr, X_te, y_te):
    rows = []
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        m = eval_metrics(y_te, model.predict(X_te))
        rows.append({
            "Model": name,
            "RMSE_Lg_H": m["Lg"]["RMSE"], "RMSE_Lg_mH": m["Lg"]["RMSE"] * 1e3,
            "MAE_Lg_H": m["Lg"]["MAE"], "MAE_Lg_mH": m["Lg"]["MAE"] * 1e3,
            "RMSE_Rg": m["Rg"]["RMSE"], "MAE_Rg": m["Rg"]["MAE"], "RMSE_Z": m["Z"]["RMSE"],
        })
    return rows


def md_table(df, cols):
    """Formats a Markdown table, bolding the minimum value in each column."""
    mins = {c: df[c].min() for c, _, _ in cols}
    lines = [
        "| Model | " + " | ".join(h for _, h, _ in cols) + " |",
        "| :--- | " + " | ".join(":---:" for _ in cols) + " |",
    ]
    for _, r in df.iterrows():
        cells = [f"**{r[c]:{f}}**" if np.isclose(r[c], mins[c]) else f"{r[c]:{f}}" for c, _, f in cols]
        lines.append(f"| **{r['Model']}** | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_benchmark_md(df, md_path="ml_models/benchmark.md"):
    summary = md_table(df, [
        ("RMSE_Lg_H", "RMSE $L_g$ [H]", ".4e"), ("MAE_Lg_H", "MAE $L_g$ [H]", ".4e"),
        ("RMSE_Rg", r"RMSE $R_g$ [$\Omega$]", ".6f"), ("MAE_Rg", r"MAE $R_g$ [$\Omega$]", ".6f"),
        ("RMSE_Z", r"$\text{RMSE}_Z$ [$\Omega$]", ".4f"),
    ])
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# Benchmark Modeli Estymacji Impedancji\n\n{summary}\n")
    print(f"[OK] Updated {md_path}")


def main():
    p = argparse.ArgumentParser(description="Benchmark VAR & TimesFM regressors.")
    p.add_argument("--tune", action="store_true")
    p.add_argument("--n-trials", type=int, default=50)
    p.add_argument("--dataset", default="data/sieciowy_baza_v1_sweep.h5")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-models", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--update-benchmark", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()

    stem = os.path.splitext(os.path.basename(args.dataset))[0].removesuffix("_sweep")
    cache = f"ml_models/var_features_{stem}.joblib"
    if os.path.exists(cache):
        d = joblib.load(cache)
        X, y = d["X"], d["y"]
    else:
        sims = load_dq_dataset(args.dataset)
        X = var_matrix(sims)
        y = np.array([[df["Lg"].iloc[0], df["Rg"].iloc[0]] for df in sims])
        os.makedirs("ml_models", exist_ok=True)
        joblib.dump({"X": X, "y": y}, cache)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=args.seed)
    scaler = StandardScaler()
    X_tr_s, X_te_s = scaler.fit_transform(X_tr), scaler.transform(X_te)

    params = tune_models(X_tr_s, y_tr, args.n_trials, args.seed) if args.tune else BEST_PARAMS
    models_var = {
        "VAR + Regresja Liniowa": LinearRegression(),
        "VAR + Drzewo Decyzyjne": DecisionTreeRegressor(random_state=args.seed),
        "VAR + Random Forest": RandomForestRegressor(n_estimators=100, random_state=args.seed),
        "VAR + XGBoost": MultiOutputRegressor(xgb.XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=args.seed)),
        "VAR + LightGBM": MultiOutputRegressor(lgb.LGBMRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=args.seed, verbose=-1)),
        "VAR + Random Forest (tuned)": RandomForestRegressor(**params["rf"]),
        "VAR + XGBoost (tuned)": MultiOutputRegressor(xgb.XGBRegressor(**params["xgb"])),
        "VAR + LightGBM (tuned)": MultiOutputRegressor(lgb.LGBMRegressor(**params["lgb"])),
    }
    rows = evaluate_suite(models_var, X_tr_s, y_tr, X_te_s, y_te)

    tfm_cache = f"ml_models/timesfm_embeddings_{stem}.joblib"
    if os.path.exists(tfm_cache):
        t = joblib.load(tfm_cache)
        Xt_tr, Xt_te, yt_tr, yt_te = train_test_split(t["features"], t["targets"], test_size=0.2, random_state=args.seed)
        st = StandardScaler()
        models_tfm = {
            "TimesFM (200M) + Ridge": Ridge(alpha=1.0),
            "TimesFM (200M) + RF": RandomForestRegressor(n_estimators=100, random_state=args.seed),
            "TimesFM (200M) + XGBoost": MultiOutputRegressor(xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=args.seed)),
            "TimesFM (200M) + LightGBM": MultiOutputRegressor(lgb.LGBMRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=args.seed, verbose=-1)),
        }
        rows.extend(evaluate_suite(models_tfm, st.fit_transform(Xt_tr), yt_tr, st.transform(Xt_te), yt_te))

    df = pd.DataFrame(rows).sort_values("RMSE_Z", ascending=False).reset_index(drop=True)
    print(df[["Model", "RMSE_Lg_mH", "RMSE_Rg", "RMSE_Z"]].to_string(index=False))

    if args.save_models:
        joblib.dump({"models_var": models_var, "scaler_var": scaler, "results": df, "best_params": params}, "ml_models/var_benchmark_models.joblib")
    if args.update_benchmark:
        write_benchmark_md(df)


if __name__ == "__main__":
    main()
