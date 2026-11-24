"""Grid Impedance Prediction Script (Lg, Rg).

Pipeline:
1. Select ML model (--ml-model, default: 'best' -> VAR + Random Forest (tuned))
2. Select training network (--trained-on, default: 'sieciowy_baza_v1')
3. Select target network (--plecs-model / --target-network, default: 'with_load_local')
4. Specify target parameters (--lg and --rg, e.g. --lg 0.0034 --rg 1.2)
5. Run live PLECS simulation (or match HDF5 sample), extract VAR features,
   predict Lg & Rg, and compare predictions against ground truth.
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from typing import Any

from src.config import (
    AVAILABLE_PLECS_MODELS,
    DEFAULT_FS,
    DEFAULT_VAR_LAG,
    ML_MODEL_ALIASES,
    parse_param_value,
    resolve_plecs_model,
)
from src.features import extract_var_features as preprocess_and_extract_var
from src.io_utils import load_simulation_sample
from src.metrics import compute_impedance_error
from src.models import load_ml_models_dict, predict_impedance_values
from src.plecs_client import simulate_live_plecs


def _acquire_simulation_data(
    target_network: str,
    plecs_info: dict[str, Any] | None,
    *,
    simulate: bool,
    file_path: str | None,
    target_lg: float | None,
    target_rg: float | None,
    sample_idx: int | None,
    server: Any = None,
):
    if simulate:
        if not plecs_info or not plecs_info.get("plecs") or not os.path.exists(plecs_info["plecs"]):
            raise FileNotFoundError(f"Nie znaleziono pliku modelu PLECS: {target_network}")
        return simulate_live_plecs(plecs_info["plecs"], target_lg, target_rg, server=server)

    if file_path:
        data_file = file_path
    elif plecs_info and plecs_info.get("data") and os.path.exists(plecs_info["data"]):
        data_file = plecs_info["data"]
    else:
        data_file = AVAILABLE_PLECS_MODELS["sieciowy_baza_v1"]["data"]

    return load_simulation_sample(
        data_file,
        target_lg=target_lg,
        target_rg=target_rg,
        sample_idx=sample_idx,
    )


def predict(
    target_network: str = "with_load_local",
    trained_on: str = "sieciowy_baza_v1",
    ml_model_name: str = "best",
    file_path: str | None = None,
    target_lg: float | None = None,
    target_rg: float | None = None,
    sample_idx: int | None = None,
    simulate: bool = True,
    server: Any = None,
) -> list[dict[str, Any]]:
    """Runs the full impedance prediction pipeline and returns structured result records."""
    _, plecs_info = resolve_plecs_model(target_network)
    trained_key, _ = resolve_plecs_model(trained_on)

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    print("=================================================================")
    print("  PLECS GRID IMPEDANCE PREDICTOR (Lg, Rg)")
    print("=================================================================")
    print(f"  Model ML (rodzaj)           : {ml_model_name}")
    print(f"  Wytrenowany na sieci        : {trained_key}")
    print(f"  Docelowa sieć symulacji     : {target_network}")
    print(f"  Zadane parametry wejściowe  : Lg = {target_lg} H, Rg = {target_rg} Ohm")
    print(f"  Tryb wykonania              : {'Live symulacja PLECS' if simulate else 'Wyszukanie w bazie HDF5'}")
    print("-----------------------------------------------------------------")

    df_raw, lg_true, rg_true = _acquire_simulation_data(
        target_network,
        plecs_info,
        simulate=simulate,
        file_path=file_path,
        target_lg=target_lg,
        target_rg=target_rg,
        sample_idx=sample_idx,
        server=server,
    )

    print("-> Wyciąganie cech VAR (transformacja dq Parka, fitting VAR(10))...")
    features = preprocess_and_extract_var(df_raw, max_p=DEFAULT_VAR_LAG, fs=DEFAULT_FS)

    models_to_test, resolved_train_net = load_ml_models_dict(ml_model_name, trained_on=trained_on)
    results: list[dict[str, Any]] = []

    print("\n" + "=" * 105)
    print(
        f"{'Model':<30} | {'Pred Lg [mH]':<13} | {'Pred Rg [Ohm]':<13} | "
        f"{'Err Lg [mH]':<12} | {'Err Rg [Ohm]':<12} | {'|dZ| [Ohm]':<10}"
    )
    print("-" * 105)

    for name, (model, scaler) in models_to_test.items():
        lg_pred, rg_pred = predict_impedance_values(features, model, scaler)

        if lg_true is not None and rg_true is not None:
            imp_err = compute_impedance_error(lg_true, rg_true, lg_pred, rg_pred)
            err_lg, err_rg, err_z = imp_err.err_lg, imp_err.err_rg, imp_err.err_z
        else:
            err_lg = abs(lg_true - lg_pred) if lg_true is not None else None
            err_rg = abs(rg_true - rg_pred) if rg_true is not None else None
            err_z = None

        err_lg_str = f"{err_lg * 1e3:.4f}" if err_lg is not None else "N/A"
        err_rg_str = f"{err_rg:.4f}" if err_rg is not None else "N/A"
        err_z_str = f"{err_z:.4f}" if err_z is not None else "N/A"

        print(
            f"{name:<30} | {lg_pred * 1e3:>11.4f} mH | {rg_pred:>11.4f} Ohm | "
            f"{err_lg_str:>10} mH | {err_rg_str:>10} Ohm | {err_z_str:>8} Ohm"
        )

        results.append(
            {
                "Model": name,
                "TrainedOn": resolved_train_net,
                "EvaluatedOn": target_network,
                "Lg_true_H": lg_true,
                "Rg_true_Ohm": rg_true,
                "Lg_pred_H": lg_pred,
                "Rg_pred_Ohm": rg_pred,
                "Err_Lg_H": err_lg,
                "Err_Rg_Ohm": err_rg,
                "Err_Z_Ohm": err_z,
            }
        )

    if lg_true is not None and rg_true is not None:
        print("-" * 105)
        print(
            f"GROUND TRUTH (Rzeczywiste): Lg = {lg_true * 1e3:.4f} mH "
            f"({lg_true:.6e} H) | Rg = {rg_true:.4f} Ohm"
        )
    print("=================================================================\n")

    return results


def list_available_options() -> None:
    """Prints available PLECS network models and ML model aliases."""
    print("\n=== DOSTĘPNE STRUKTURY SIECI PLECS ===")
    for key, info in AVAILABLE_PLECS_MODELS.items():
        print(f"  * {key}")
        print(f"      Plik modelu: {info['plecs']} (istnieje: {os.path.exists(info['plecs'])})")
        print(
            f"      Dane sweepu: {info['data']} "
            f"(istnieje: {os.path.exists(info['data']) if info['data'] else False})"
        )
        print(f"      Aliasy     : {', '.join(info['aliases'])}")

    print("\n=== DOSTĘPNE MODELE ML ===")
    print("  * 'best'      : Wybiera najlepszy dostrojony model z benchmarku (VAR + Random Forest tuned)")
    print("  * 'all'       : Testuje wszystkie 8 modeli zbiorczo")
    for alias, full in sorted(ML_MODEL_ALIASES.items()):
        if alias not in ("best", "najlepszy"):
            print(f"  * {alias:<12} -> {full}")
    print("\n  Można także podać własną ścieżkę do pliku .joblib.\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Estymacja parametrów impedancji sieci (Lg, Rg) z symulacji PLECS za pomocą modeli ML."
    )
    parser.add_argument(
        "--ml-model",
        "--model",
        type=str,
        default="best",
        help=(
            "Model ML: 'best' (najlepszy z benchmarku), 'all', 'rf_tuned', 'lgb_tuned', "
            "'xgb_tuned', 'rf', 'xgb', 'lgb', 'dt', 'lr' (default: 'best')"
        ),
    )
    parser.add_argument(
        "--trained-on",
        type=str,
        default="sieciowy_baza_v1",
        help=(
            "Na jakiej sieci wytrenowano model ML: 'sieciowy_baza_v1', "
            "'with_load_local', 'without_load_local' (default: 'sieciowy_baza_v1')"
        ),
    )
    parser.add_argument(
        "--plecs-model",
        "--target-network",
        type=str,
        default="with_load_local",
        help=(
            "Na jakiej sieci odpalić predykcję: 'with_load_local', 'without_load_local', "
            "'sieciowy_baza_v1' (aliasy: 'duzy', 'baza') (default: 'with_load_local')"
        ),
    )
    parser.add_argument(
        "--lg",
        type=str,
        default="0.0034",
        help="Zadana indukcyjność Lg sieci do symulacji (np. '0.0034', '3.4mH', '0.5mH') (default: '0.0034')",
    )
    parser.add_argument(
        "--rg",
        type=str,
        default="1.2",
        help="Zadana rezystancja Rg sieci do symulacji (np. '1.2', '1.2 Ohm', '0.05') (default: '1.2')",
    )
    parser.add_argument(
        "--from-dataset",
        action="store_true",
        help="Zamiast odpalać solwer PLECS na żywo, znajdź najbliższy punkt w pre-symulowanym pliku HDF5",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Wymuś uruchomienie symulacji na żywo w PLECS (domyślnie włączone)",
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Własny plik z danymi symulacji (.h5, .csv, .txt)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Wyświetl listę dostępnych modeli i sieci, a następnie zakończ",
    )
    args = parser.parse_args()

    if args.list:
        list_available_options()
        return

    target_lg = parse_param_value(args.lg)
    target_rg = parse_param_value(args.rg)
    do_simulate = not (args.from_dataset or args.file is not None)
    if args.simulate and not args.from_dataset and args.file is None:
        do_simulate = True

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        predict(
            target_network=args.plecs_model,
            trained_on=args.trained_on,
            ml_model_name=args.ml_model,
            file_path=args.file,
            target_lg=target_lg,
            target_rg=target_rg,
            simulate=do_simulate,
        )


__all__ = [
    "AVAILABLE_PLECS_MODELS",
    "ML_MODEL_ALIASES",
    "list_available_options",
    "load_ml_models_dict",
    "load_simulation_sample",
    "main",
    "parse_param_value",
    "predict",
    "preprocess_and_extract_var",
    "resolve_plecs_model",
    "simulate_live_plecs",
]

if __name__ == "__main__":
    main()
