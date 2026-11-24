"""Compare raw vs per-unit normalized VAR predictions on live PLECS or HDF5 datasets."""

import argparse

import pandas as pd

from src.ml import impedance_error, load_models, predict_one, var_features
from src.plecs import connect_plecs, load_sample, resolve_network, simulate_live

TEST_POINTS = [
    ("Punkt bazowy (z zapytania)", 0.0034, 1.2),
    ("Sztywna sieć (Strong Grid)", 0.0001, 0.02),
    ("Średnia sieć 15kV (Nominal)", 0.00055, 0.06),
    ("Miękka sieć (Weak Grid)", 0.0010, 0.20),
]

TARGET_NETWORKS = [
    ("with_load_local", "15kV Z load local"),
    ("without_load_local", "15kV Bez load local"),
]


def run_live_eval(use_live_plecs=True, ml_model="best", trained_on="sieciowy_baza_v1", excel_path="wyniki_live_plecs.xlsx"):
    models, _ = load_models(ml_model, trained_on=trained_on)
    model, scaler = next(iter(models.values()))
    server = connect_plecs() if use_live_plecs else None
    rows = []

    for net_key, net_label in TARGET_NETWORKS:
        _, info = resolve_network(net_key)
        for name, lg, rg in TEST_POINTS:
            df, lg_act, rg_act = (
                simulate_live(info["plecs"], lg, rg, server=server)
                if use_live_plecs
                else load_sample(info["data"], lg=lg, rg=rg)
            )
            lg_t = lg if lg_act is None else lg_act
            rg_t = rg if rg_act is None else rg_act

            lg_r, rg_r = predict_one(var_features(df, normalize=False), model, scaler)
            lg_n, rg_n = predict_one(var_features(df, normalize=True), model, scaler)
            _, _, ez_r = impedance_error(lg_t, rg_t, lg_r, rg_r)
            _, _, ez_n = impedance_error(lg_t, rg_t, lg_n, rg_n)

            rows.append({
                "Scenariusz": name, "Sieć": net_label,
                "Lg_zadane_mH": round(lg_t * 1e3, 3), "Rg_zadane_Ω": round(rg_t, 3),
                "Pred_Lg_Raw_mH": round(lg_r * 1e3, 3), "Pred_Rg_Raw_Ω": round(rg_r, 3), "Błąd_Z_Raw_Ω": round(ez_r, 4),
                "Pred_Lg_Norm_mH": round(lg_n * 1e3, 3), "Pred_Rg_Norm_Ω": round(rg_n, 3), "Błąd_Z_Norm_Ω": round(ez_n, 4),
            })

    df_out = pd.DataFrame(rows)
    df_out.to_excel(excel_path, index=False)
    print(f"[OK] Saved: {excel_path}\n{df_out.to_string(index=False)}")
    return df_out


def main():
    p = argparse.ArgumentParser(description="Live PLECS / HDF5 raw vs normalized comparison.")
    p.add_argument("--from-dataset", action="store_true")
    p.add_argument("--ml-model", default="best")
    p.add_argument("--trained-on", default="sieciowy_baza_v1")
    p.add_argument("--output", default="wyniki_live_plecs.xlsx")
    args = p.parse_args()
    run_live_eval(not args.from_dataset, args.ml_model, args.trained_on, args.output)


if __name__ == "__main__":
    main()
