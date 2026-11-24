"""Run realistic 15kV grid impedance scenarios and export an Excel report."""

from __future__ import annotations

import argparse
from typing import Any

import pandas as pd

from predict_impedance import predict
from src.config import load_plecs_env, parse_param_value
from src.plecs_client import ensure_plecs_running

# Physically meaningful grid operating points: (Scenario name, Lg, Rg)
SCENARIOS: list[tuple[str, str, str]] = [
    ("Punkt bazowy (z zapytania)", "0.0034", "1.2"),
    ("Bardzo sztywna stacja (Strong Grid)", "0.10mH", "0.02"),
    ("Sztywna sieć napowietrzna (Indukcyjna)", "0.35mH", "0.025"),
    ("Typowa linia kablowa SN (Równowaga X/R)", "0.25mH", "0.08"),
    ("Typowa sieć rozdzielcza 15kV (Średnia)", "0.55mH", "0.06"),
    ("Długa linia napowietrzna SN", "0.75mH", "0.09"),
    ("Sieć wiejska / peryferyjna (Miękka)", "0.90mH", "0.14"),
    ("Bardzo miękka sieć (Very Weak Grid)", "1.00mH", "0.20"),
    ("Sieć silnie rezystancyjna (Odcinek nN/SN)", "0.15mH", "0.18"),
    ("Sieć czysto indukcyjna (Blisko trafo WN/SN)", "0.65mH", "0.015"),
]

# (network_key, display_label, excel_sheet_name)
NETWORKS: list[tuple[str, str, str]] = [
    ("with_load_local", "15kV Z load local", "Z_Load_Local"),
    ("without_load_local", "15kV Bez load local", "Bez_Load_Local"),
]


def run_all(
    use_dataset: bool = True,
    ml_model: str = "best",
    trained_on: str = "sieciowy_baza_v1",
    excel_path: str = "wyniki_predykcji_15kV.xlsx",
) -> pd.DataFrame:
    """Runs all 15kV scenarios across configured networks and exports Excel worksheets."""
    results: list[dict[str, Any]] = []
    server = None
    if not use_dataset:
        host, plecs_bin = load_plecs_env()
        server = ensure_plecs_running(host, plecs_bin)

    for net_key, net_label, _ in NETWORKS:
        print("\n" + "=" * 74)
        print(f"  OBLICZENIA DLA: {net_label}")
        print("=" * 74)

        for name, lg_str, rg_str in SCENARIOS:
            lg_val = parse_param_value(lg_str)
            rg_val = parse_param_value(rg_str)

            print(f"\n--> Test: {name} (Zadane: Lg={lg_str}, Rg={rg_str} Ohm)")
            res = predict(
                target_network=net_key,
                trained_on=trained_on,
                ml_model_name=ml_model,
                target_lg=lg_val,
                target_rg=rg_val,
                simulate=not use_dataset,
                server=server,
            )

            for item in res:
                item["Scenariusz"] = name
                item["TypSieci"] = net_label
                results.append(item)

    df = pd.DataFrame(results)
    df_table = pd.DataFrame(
        {
            "Scenariusz": df["Scenariusz"],
            "Typ sieci": df["TypSieci"],
            "Lg zadane [mH]": df["Lg_true_H"] * 1e3,
            "Rg zadane [Ω]": df["Rg_true_Ohm"],
            "Lg pred [mH]": df["Lg_pred_H"] * 1e3,
            "Rg pred [Ω]": df["Rg_pred_Ohm"],
            "Błąd Lg [mH]": df["Err_Lg_H"] * 1e3,
            "Błąd Rg [Ω]": df["Err_Rg_Ohm"],
            "Błąd |dZ| [Ω]": df["Err_Z_Ohm"],
        }
    )

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        df_table.to_excel(writer, sheet_name="Wszystkie_Scenariusze", index=False)

        metrics = []
        for _, net_label, sheet_name in NETWORKS:
            sub = df_table[df_table["Typ sieci"] == net_label]
            sub.to_excel(writer, sheet_name=sheet_name, index=False)

            rmse_lg = float((sub["Błąd Lg [mH]"] ** 2).mean() ** 0.5)
            rmse_rg = float((sub["Błąd Rg [Ω]"] ** 2).mean() ** 0.5)
            rmse_z = float((sub["Błąd |dZ| [Ω]"] ** 2).mean() ** 0.5)
            metrics.append(
                {
                    "Sieć": net_label,
                    "RMSE Lg [mH]": round(rmse_lg, 3),
                    "RMSE Rg [Ω]": round(rmse_rg, 3),
                    "RMSE |dZ| [Ω]": round(rmse_z, 4),
                }
            )
        pd.DataFrame(metrics).to_excel(writer, sheet_name="Metryki_RMSE", index=False)

    print(f"\n[OK] Pomyślnie wygenerowano plik Excel: {excel_path}")
    return df_table


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 10 realistic 15kV grid impedance scenarios and export to Excel."
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run live PLECS simulations instead of matching HDF5 dataset samples",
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
        default="wyniki_predykcji_15kV.xlsx",
        help="Output Excel report path (default: 'wyniki_predykcji_15kV.xlsx')",
    )
    args = parser.parse_args()

    run_all(
        use_dataset=not args.simulate,
        ml_model=args.ml_model,
        trained_on=args.trained_on,
        excel_path=args.output,
    )


if __name__ == "__main__":
    main()
