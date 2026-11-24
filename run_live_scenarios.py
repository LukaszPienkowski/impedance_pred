"""Live PLECS Simulation & Prediction Benchmark (Standard vs Normalized p.u.)."""

from __future__ import annotations

import argparse
from typing import Any

import pandas as pd

from src.config import DEFAULT_FS, DEFAULT_VAR_LAG, load_plecs_env, resolve_plecs_model
from src.features import extract_var_features
from src.io_utils import load_simulation_sample
from src.metrics import ImpedanceError, compute_impedance_error
from src.models import load_ml_models_dict, predict_impedance_values
from src.plecs_client import ensure_plecs_running, simulate_live_plecs

# 4 concise physical grid scenarios (including the baseline 3.4 mH, 1.2 Ohm point)
TEST_POINTS: list[tuple[str, float, float]] = [
    ("Punkt bazowy (z zapytania)", 0.0034, 1.2),
    ("Sztywna sieć (Strong Grid)", 0.0001, 0.02),
    ("Średnia sieć 15kV (Nominal)", 0.00055, 0.06),
    ("Miękka sieć (Weak Grid)", 0.0010, 0.20),
]

TARGET_NETWORKS: list[tuple[str, str]] = [
    ("with_load_local", "15kV Z load local"),
    ("without_load_local", "15kV Bez load local"),
]


def _predict_variant(
    df_raw: pd.DataFrame,
    actual_lg: float,
    actual_rg: float,
    model: Any,
    scaler: Any,
    *,
    normalize: bool,
    fs: int = DEFAULT_FS,
    max_p: int = DEFAULT_VAR_LAG,
) -> tuple[float, float, ImpedanceError]:
    features = extract_var_features(df_raw, max_p=max_p, fs=fs, normalize=normalize)
    lg_pred, rg_pred = predict_impedance_values(features, model, scaler)
    err = compute_impedance_error(actual_lg, actual_rg, lg_pred, rg_pred)
    return lg_pred, rg_pred, err


def run_live_eval(
    use_live_plecs: bool = True,
    ml_model: str = "best",
    trained_on: str = "sieciowy_baza_v1",
    excel_path: str = "wyniki_live_plecs.xlsx",
) -> pd.DataFrame:
    """Evaluates raw vs per-unit normalized VAR features on live PLECS or HDF5 data."""
    print(f"-> Wczytywanie modelu ML ({ml_model}, trained on {trained_on})...", flush=True)
    models_dict, _ = load_ml_models_dict(ml_model, trained_on=trained_on)
    model, scaler = next(iter(models_dict.values()))

    server = None
    if use_live_plecs:
        host, plecs_bin = load_plecs_env()
        server = ensure_plecs_running(host, plecs_bin)

    results: list[dict[str, Any]] = []
    mode_desc = "PLECS Live" if use_live_plecs else "Dataset HDF5"

    for net_key, net_label in TARGET_NETWORKS:
        _, plecs_info = resolve_plecs_model(net_key)
        if not plecs_info:
            raise ValueError(f"Unknown network key: {net_key}")

        plecs_file = plecs_info["plecs"]
        data_file = plecs_info["data"]

        for name, lg, rg in TEST_POINTS:
            print(
                f"\n[{mode_desc}] {net_label} | {name} "
                f"(Lg={lg * 1e3:.2f} mH, Rg={rg:.3f} Ohm)...",
                flush=True,
            )

            if use_live_plecs:
                df_raw, lg_act, rg_act = simulate_live_plecs(plecs_file, lg, rg, server=server)
            else:
                df_raw, lg_act, rg_act = load_simulation_sample(
                    data_file, target_lg=lg, target_rg=rg
                )

            actual_lg = lg_act if lg_act is not None else lg
            actual_rg = rg_act if rg_act is not None else rg

            lg_raw, rg_raw, err_raw = _predict_variant(
                df_raw, actual_lg, actual_rg, model, scaler, normalize=False
            )
            lg_norm, rg_norm, err_norm = _predict_variant(
                df_raw, actual_lg, actual_rg, model, scaler, normalize=True
            )

            results.append(
                {
                    "Scenariusz": name,
                    "Sieć": net_label,
                    "Lg_zadane_mH": round(actual_lg * 1e3, 3),
                    "Rg_zadane_Ω": round(actual_rg, 3),
                    "Pred_Lg_Raw_mH": round(lg_raw * 1e3, 3),
                    "Pred_Rg_Raw_Ω": round(rg_raw, 3),
                    "Błąd_Z_Raw_Ω": round(err_raw.err_z, 4),
                    "Pred_Lg_Norm_mH": round(lg_norm * 1e3, 3),
                    "Pred_Rg_Norm_Ω": round(rg_norm, 3),
                    "Błąd_Z_Norm_Ω": round(err_norm.err_z, 4),
                }
            )

    df_out = pd.DataFrame(results)
    df_out.to_excel(excel_path, index=False)

    print("\n" + "=" * 110, flush=True)
    print(f"[OK] Pomyślnie zapisano wyniki do: {excel_path}", flush=True)
    print("=" * 110, flush=True)
    with pd.option_context("display.max_columns", 15, "display.width", 1000):
        print(df_out.to_string(index=False), flush=True)

    return df_out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare raw vs p.u. normalized VAR predictions on live PLECS or HDF5 datasets."
    )
    parser.add_argument(
        "--from-dataset",
        action="store_true",
        help="Use pre-simulated HDF5 datasets instead of live PLECS simulations",
    )
    parser.add_argument("--ml-model", type=str, default="best", help="ML model selector (default: 'best')")
    parser.add_argument(
        "--trained-on",
        type=str,
        default="sieciowy_baza_v1",
        help="Training network for ML model (default: 'sieciowy_baza_v1')",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="wyniki_live_plecs.xlsx",
        help="Output Excel report path (default: 'wyniki_live_plecs.xlsx')",
    )
    args = parser.parse_args()

    run_live_eval(
        use_live_plecs=not args.from_dataset,
        ml_model=args.ml_model,
        trained_on=args.trained_on,
        excel_path=args.output,
    )


if __name__ == "__main__":
    main()
