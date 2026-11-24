"""Central configuration, physical constants, model registry, and CLI parsers."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from dotenv import load_dotenv

GRID_FREQ_HZ: float = 50.0
GRID_OMEGA: float = 2.0 * np.pi * GRID_FREQ_HZ  # ~314.159 rad/s

DEFAULT_FS: int = 10_000
DEFAULT_VAR_LAG: int = 10
DEFAULT_WINDOW_SEC: float = 0.1
DEFAULT_H5_WINDOW_SEC: float = 0.15

SIGNAL_COLUMNS: tuple[str, str, str] = ("Signal_1", "Signal_2", "Signal_3")
TARGET_COLUMNS: tuple[str, str] = ("Lg", "Rg")

DEFAULT_MODELS_DIR: str = "models"
DEFAULT_DATA_DIR: str = "data"
DEFAULT_ML_MODELS_DIR: str = "ml_models"
DEFAULT_PLECS_HOST: str = "http://localhost:1080/RPC2"

AVAILABLE_PLECS_MODELS: dict[str, dict[str, Any]] = {
    "sieciowy_baza_v1": {
        "plecs": "models/sieciowy_baza_v1.plecs",
        "data": "data/sieciowy_baza_v1_sweep.h5",
        "model": "ml_models/sieciowy_baza_v1_impedance_model.joblib",
        "benchmark_models": "ml_models/var_benchmark_models.joblib",
        "aliases": [
            "baza_v1",
            "v1",
            "sieciowy_baza_v1.plecs",
            "maly",
            "baza",
            "sieciowy_baza",
        ],
    },
    "with_load_local": {
        "plecs": "models/sieciowy_baza_15kV_with_load_local.plecs",
        "data": "data/sieciowy_baza_15kV_with_load_local_sweep.h5",
        "model": "ml_models/sieciowy_baza_15kV_with_load_local_impedance_model.joblib",
        "aliases": [
            "sieciowy_baza_15kV_with_load_local",
            "with_load",
            "load_local",
            "duzy_z_obciazeniem",
            "duzy_load",
            "15kv_load",
        ],
    },
    "without_load_local": {
        "plecs": "models/sieciowy_baza_15kV_without_load_local.plecs",
        "data": "data/sieciowy_baza_15kV_without_load_local_sweep.h5",
        "model": "ml_models/sieciowy_baza_15kV_without_load_local_impedance_model.joblib",
        "aliases": [
            "sieciowy_baza_15kV_without_load_local",
            "without_load",
            "no_load",
            "duzy",
            "duzy_bez_obciazenia",
            "15kv",
            "duzy_model",
        ],
    },
}

ML_MODEL_ALIASES: dict[str, str] = {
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


def load_plecs_env() -> tuple[str, str | None]:
    """Loads PLECS XML-RPC host address and executable path from .env / environment."""
    load_dotenv(override=True)
    host = os.getenv("PLECS_HOST_ADDRESS", DEFAULT_PLECS_HOST)
    plecs_path = os.getenv("PLECS_PATH")
    return host, plecs_path


def parse_param_value(val_str: str | float | int | None) -> float | None:
    """Parses electrical parameter strings such as '1mH', '500uH', '0.5m', '1e-3', or '1.2 Ohm'."""
    if val_str is None:
        return None
    if isinstance(val_str, (int, float)):
        return float(val_str)

    s = str(val_str).strip().lower()
    if not s:
        return None

    # Check resistance units first so 'ohm' / 'om' are not misread as trailing 'm' (milli).
    for suffix in ("ohma", "ohm", "om", "ω", "Ω"):
        if s.endswith(suffix):
            return float(s[: -len(suffix)].strip())

    if s.endswith("mh"):
        return float(s[:-2].strip()) * 1e-3
    if s.endswith("uh") or s.endswith("μh") or s.endswith("µh"):
        return float(s[:-2].strip()) * 1e-6
    if s.endswith("m"):
        return float(s[:-1].strip()) * 1e-3
    if s.endswith("h"):
        return float(s[:-1].strip())

    return float(s)


def resolve_plecs_model(plecs_arg: str | None) -> tuple[str, dict[str, Any] | None]:
    """Resolves a network key, alias, or .plecs path to (canonical_key, model_info)."""
    if not plecs_arg:
        return "sieciowy_baza_v1", AVAILABLE_PLECS_MODELS["sieciowy_baza_v1"]

    clean_arg = plecs_arg.strip().lower()
    for key, info in AVAILABLE_PLECS_MODELS.items():
        if clean_arg == key.lower() or clean_arg in (a.lower() for a in info["aliases"]):
            return key, info
        if os.path.basename(info["plecs"]).lower() == clean_arg:
            return key, info

    if os.path.exists(plecs_arg):
        stem = os.path.splitext(os.path.basename(plecs_arg))[0]
        return stem, {"plecs": plecs_arg, "data": None, "model": None, "aliases": []}

    return plecs_arg, None


def resolve_model_path(model_input: str, models_dir: str = DEFAULT_MODELS_DIR) -> str | None:
    """Resolves a model name, alias, or path to an existing .plecs file path."""
    _, info = resolve_plecs_model(model_input)
    if info and info.get("plecs") and os.path.isfile(info["plecs"]):
        return info["plecs"]

    candidates = [
        model_input,
        os.path.join(models_dir, model_input),
        f"{model_input}.plecs",
        os.path.join(models_dir, f"{model_input}.plecs"),
    ]
    for candidate in candidates:
        if os.path.isfile(candidate) and candidate.endswith(".plecs"):
            return candidate
    return None
