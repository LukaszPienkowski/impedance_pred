"""Signal processing (Park dq, VAR), impedance metrics, and ML model helpers."""

import glob
import os

import joblib
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.api import VAR

from src.plecs import NETWORKS, SIGNAL_COLS, extract_params, load_h5_runs, resolve_network

OMEGA = 2 * np.pi * 50  # 50 Hz angular frequency (rad/s)

MODEL_ALIASES = {
    "best": "VAR + Random Forest (tuned)",
    "najlepszy": "VAR + Random Forest (tuned)",
    "rf": "VAR + Random Forest",
    "random_forest": "VAR + Random Forest",
    "rf_tuned": "VAR + Random Forest (tuned)",
    "rf-tuned": "VAR + Random Forest (tuned)",
    "xgb": "VAR + XGBoost",
    "xgboost": "VAR + XGBoost",
    "xgb_tuned": "VAR + XGBoost (tuned)",
    "xgb-tuned": "VAR + XGBoost (tuned)",
    "lgb": "VAR + LightGBM",
    "lightgbm": "VAR + LightGBM",
    "lgb_tuned": "VAR + LightGBM (tuned)",
    "lgb-tuned": "VAR + LightGBM (tuned)",
    "dt": "VAR + Drzewo Decyzyjne",
    "tree": "VAR + Drzewo Decyzyjne",
    "lr": "VAR + Regresja Liniowa",
    "linear": "VAR + Regresja Liniowa",
}


def park_dq(df, freq=50):
    """Applies Park (dq0) transformation to 3-phase signals."""
    theta = 2 * np.pi * freq * df["Time"].to_numpy()
    va, vb, vc = (df[c].to_numpy() for c in SIGNAL_COLS)
    s = 2 * np.pi / 3
    vd = (2 / 3) * (va * np.cos(theta) + vb * np.cos(theta - s) + vc * np.cos(theta + s))
    vq = -(2 / 3) * (va * np.sin(theta) + vb * np.sin(theta - s) + vc * np.sin(theta + s))
    return pd.DataFrame({"Vd": vd, "Vq": vq})


def resample_df(df, fs=10000, window=0.1, normalize=False, noise=0.0):
    """Resamples 3-phase signals to uniform sampling rate `fs` over the final `window` seconds."""
    t = df["Time"].to_numpy()
    t_new = np.arange(max(t[0], t[-1] - window), t[-1], 1.0 / fs)
    out = {"Time": t_new}
    for col in SIGNAL_COLS:
        sig = interp1d(t, df[col].to_numpy(), kind="linear", fill_value="extrapolate")(t_new)
        if normalize:
            peak = np.max(np.abs(sig))
            if peak > 1e-6:
                sig = sig / peak
        if noise > 0:
            sig = sig + np.random.normal(0, noise, size=len(t_new))
        out[col] = sig
    return pd.DataFrame(out)


def var_features(df, max_p=10, fs=10000, window=0.1, normalize=False):
    """Resamples raw 3-phase signals, applies Park dq, and returns VAR(max_p) features (1, N)."""
    df_dq = park_dq(resample_df(df, fs=fs, window=window, normalize=normalize))
    return VAR(df_dq[["Vd", "Vq"]]).fit(max_p).params.values.flatten().reshape(1, -1)


def var_matrix(sims, max_p=10):
    """Extracts VAR(max_p) feature matrix from a list of Park-transformed DataFrames."""
    return np.array([VAR(df[["Vd", "Vq"]]).fit(max_p).params.values.flatten() for df in sims])


def load_dq_dataset(source, fs=10000, noise=1e-6):
    """Loads an HDF5 sweep or TXT directory, resamples at `fs`, and applies Park dq."""
    raw = []
    if os.path.isfile(source) and source.endswith(".h5"):
        raw = load_h5_runs(source)
    elif os.path.isdir(source):
        files = glob.glob(os.path.join(source, "res_Lg_*_Rg_*.txt")) or glob.glob(
            os.path.join(source, "*", "res_Lg_*_Rg_*.txt")
        )
        for f in files:
            lg, rg = extract_params(f)
            if lg is not None:
                df = pd.read_csv(f, sep="\t")
                df["Lg"], df["Rg"] = lg, rg
                raw.append(df)

    sims = []
    reserved = {"Time", *SIGNAL_COLS}
    for df in raw:
        df_dq = park_dq(resample_df(df, fs=fs, noise=noise))
        for col in (c for c in df.columns if c not in reserved):
            df_dq[col] = df[col].iloc[0]
        sims.append(df_dq)
    return sims


def rmse_z(err_lg, err_rg):
    """Complex impedance error modulus |dZ| = sqrt(err_rg^2 + (omega * err_lg)^2)."""
    return float(np.hypot(err_rg, OMEGA * err_lg))


def impedance_error(lg_true, rg_true, lg_pred, rg_pred):
    """Returns (err_lg [H], err_rg [Ohm], err_z [Ohm])."""
    el, er = abs(lg_true - lg_pred), abs(rg_true - rg_pred)
    return el, er, rmse_z(el, er)


def eval_metrics(y_true, y_pred, names=("Lg", "Rg")):
    """Computes RMSE, MAE, relative MAE%, and complex RMSE_Z."""
    yt, yp = np.atleast_2d(y_true), np.atleast_2d(y_pred)
    out = {}
    for i, name in enumerate(names):
        rmse = float(np.sqrt(mean_squared_error(yt[:, i], yp[:, i])))
        mae = float(mean_absolute_error(yt[:, i], yp[:, i]))
        mean_v, span_v = float(np.mean(np.abs(yt[:, i]))), float(np.ptp(yt[:, i]))
        out[name] = {
            "RMSE": rmse,
            "MAE": mae,
            "MAE_PCT_MEAN": mae / mean_v * 100 if mean_v > 0 else 0.0,
            "MAE_PCT_RANGE": mae / span_v * 100 if span_v > 0 else 0.0,
        }
    if "Lg" in out and "Rg" in out:
        out["Z"] = {"RMSE": rmse_z(out["Lg"]["RMSE"], out["Rg"]["RMSE"])}
    return out


def load_models(selector="best", trained_on="sieciowy_baza_v1"):
    """Loads {model_name: (model, scaler)} for a selector ('best', 'all', alias, or .joblib)."""
    key, info = resolve_network(trained_on)
    sel = selector.strip().lower()

    if os.path.isfile(selector) and selector.endswith(".joblib"):
        d = joblib.load(selector)
        return {os.path.splitext(os.path.basename(selector))[0]: (d.get("regressor") or d.get("model"), d.get("scaler"))}, key

    path = (info or {}).get("benchmark") or (info or {}).get("model") or f"ml_models/{key}_impedance_model.joblib"
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")

    d = joblib.load(path)
    models = d.get("models_var", {})
    scaler = d.get("scaler_var") or d.get("scaler")

    if not models:
        return {f"Random Forest ({key})": (d.get("regressor") or d.get("model"), scaler)}, key
    if sel == "all":
        return {n: (m, scaler) for n, m in models.items()}, key
    target = MODEL_ALIASES.get(sel)
    if target in models:
        return {target: (models[target], scaler)}, key
    for n, m in models.items():
        if sel == n.lower():
            return {n: (m, scaler)}, key
    raise ValueError(f"Unknown ML model '{selector}'. Available: 'best', 'all', {list(MODEL_ALIASES)}")


def predict_one(features, model, scaler=None):
    """Predicts (Lg [H], Rg [Ohm]) for a single feature row."""
    x = scaler.transform(features) if scaler is not None else features
    p = model.predict(x)[0]
    return float(p[0]), float(p[1])


def train_and_save_rf(sims, model_path, metrics_path=None, max_p=10, fs=10000):
    """Trains VAR + MultiOutput RandomForest on dq DataFrames and saves model + metrics."""
    X = var_matrix(sims, max_p=max_p)
    y = np.array([[df["Lg"].iloc[0], df["Rg"].iloc[0]] for df in sims])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    regr = MultiOutputRegressor(RandomForestRegressor(n_estimators=250, random_state=42))
    regr.fit(scaler.fit_transform(X_tr), y_tr)
    metrics = eval_metrics(y_te, regr.predict(scaler.transform(X_te)))

    os.makedirs(os.path.dirname(os.path.abspath(model_path)), exist_ok=True)
    joblib.dump({"regressor": regr, "scaler": scaler, "max_p": max_p, "fs": fs, "target_cols": ["Lg", "Rg"]}, model_path)

    metrics_path = metrics_path or f"{os.path.splitext(model_path)[0]}_metrics.txt"
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write(f"Model: {os.path.basename(model_path)} | Samples: {len(sims)} | VAR lag: {max_p}\n\n")
        for k in ("Lg", "Rg"):
            m = metrics[k]
            f.write(f"{k}: RMSE={m['RMSE']:.6e}, MAE={m['MAE']:.6e}, MAE%(mean)={m['MAE_PCT_MEAN']:.2f}%, MAE%(range)={m['MAE_PCT_RANGE']:.2f}%\n")
    print(f"[OK] Saved model to {model_path} and metrics to {metrics_path}")
    return metrics


def eval_saved_model(sims, model_path, indices=None):
    """Evaluates a saved joblib model on `sims` (optionally sliced by `indices`)."""
    d = joblib.load(model_path)
    sub = [sims[i] for i in indices] if indices is not None else sims
    X = var_matrix(sub, max_p=d.get("max_p", 10))
    y_true = np.array([[df["Lg"].iloc[0], df["Rg"].iloc[0]] for df in sub])
    y_pred = d["regressor"].predict(d["scaler"].transform(X))
    return eval_metrics(y_true, y_pred)
