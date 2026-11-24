"""Run 10 realistic 15kV grid impedance scenarios and export an Excel report."""

import argparse

import pandas as pd

from predict_impedance import predict
from src.plecs import connect_plecs, parse_value

SCENARIOS = [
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

TARGET_NETWORKS = [
    ("with_load_local", "15kV Z load local", "Z_Load_Local"),
    ("without_load_local", "15kV Bez load local", "Bez_Load_Local"),
]


def run_all(use_dataset=True, ml_model="best", trained_on="sieciowy_baza_v1", excel_path="wyniki_predykcji_15kV.xlsx"):
    server = None if use_dataset else connect_plecs()
    rows = []

    for net_key, net_label, _ in TARGET_NETWORKS:
        for name, lg_s, rg_s in SCENARIOS:
            for item in predict(
                target_network=net_key, trained_on=trained_on, ml_model_name=ml_model,
                target_lg=parse_value(lg_s), target_rg=parse_value(rg_s),
                simulate=not use_dataset, server=server,
            ):
                rows.append({
                    "Scenariusz": name, "Typ sieci": net_label,
                    "Lg zadane [mH]": item["Lg_true_H"] * 1e3, "Rg zadane [Ω]": item["Rg_true_Ohm"],
                    "Lg pred [mH]": item["Lg_pred_H"] * 1e3, "Rg pred [Ω]": item["Rg_pred_Ohm"],
                    "Błąd Lg [mH]": item["Err_Lg_H"] * 1e3, "Błąd Rg [Ω]": item["Err_Rg_Ohm"],
                    "Błąd |dZ| [Ω]": item["Err_Z_Ohm"],
                })

    df = pd.DataFrame(rows)
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Wszystkie_Scenariusze", index=False)
        metrics = []
        for _, label, sheet in TARGET_NETWORKS:
            sub = df[df["Typ sieci"] == label]
            sub.to_excel(writer, sheet_name=sheet, index=False)
            metrics.append({
                "Sieć": label,
                "RMSE Lg [mH]": round(float((sub["Błąd Lg [mH]"] ** 2).mean() ** 0.5), 3),
                "RMSE Rg [Ω]": round(float((sub["Błąd Rg [Ω]"] ** 2).mean() ** 0.5), 3),
                "RMSE |dZ| [Ω]": round(float((sub["Błąd |dZ| [Ω]"] ** 2).mean() ** 0.5), 4),
            })
        pd.DataFrame(metrics).to_excel(writer, sheet_name="Metryki_RMSE", index=False)

    print(f"[OK] Saved: {excel_path}")
    return df


def main():
    p = argparse.ArgumentParser(description="Run 10 15kV scenarios and save Excel report.")
    p.add_argument("--simulate", action="store_true")
    p.add_argument("--ml-model", default="best")
    p.add_argument("--trained-on", default="sieciowy_baza_v1")
    p.add_argument("--output", default="wyniki_predykcji_15kV.xlsx")
    args = p.parse_args()
    run_all(not args.simulate, args.ml_model, args.trained_on, args.output)


if __name__ == "__main__":
    main()
