"""Compare ML predictions on N evenly spaced common 15kV sweep points (no-load vs with-load)."""

import argparse

import h5py
import numpy as np
import pandas as pd

from src.ml import impedance_error, load_models, predict_one, var_features
from src.plecs import NETWORKS, slice_window


def run_evaluation(ml_model="best", trained_on="sieciowy_baza_v1", n_points=10, target_scr=10.0):
    models, _ = load_models(ml_model, trained_on=trained_on)
    model, scaler = next(iter(models.values()))
    f_no_path = NETWORKS["without_load_local"]["data"]
    f_with_path = NETWORKS["with_load_local"]["data"]

    with h5py.File(f_no_path, "r") as f_no, h5py.File(f_with_path, "r") as f_with:
        r_no = f_no["runs"] if "runs" in f_no else f_no
        r_with = f_with["runs"] if "runs" in f_with else f_with

        common = [
            {"key": k, "Lg": float(r_no[k].attrs["Lg"]), "Rg": float(r_no[k].attrs["Rg"]), "SCR": float(r_no[k].attrs.get("SCR", target_scr))}
            for k in r_no if k in r_with
        ]
        df_pts = pd.DataFrame(common)
        df_pts = df_pts[np.isclose(df_pts["SCR"], target_scr)].sort_values(["Lg", "Rg"]).reset_index(drop=True)
        picked = df_pts.iloc[np.linspace(0, len(df_pts) - 1, min(n_points, len(df_pts)), dtype=int)]

        rows = []
        for nr, (_, pt) in enumerate(picked.iterrows(), 1):
            k, lg_t, rg_t = pt["key"], pt["Lg"], pt["Rg"]
            df_no = slice_window(r_no[k]["Time"][:], r_no[k]["Values"], window=0.1, max_signals=3)
            df_wi = slice_window(r_with[k]["Time"][:], r_with[k]["Values"], window=0.1, max_signals=3)

            lg_no, rg_no = predict_one(var_features(df_no), model, scaler)
            lg_wi, rg_wi = predict_one(var_features(df_wi), model, scaler)
            el_no, er_no, ez_no = impedance_error(lg_t, rg_t, lg_no, rg_no)
            el_wi, er_wi, ez_wi = impedance_error(lg_t, rg_t, lg_wi, rg_wi)

            rows.append({
                "Nr": nr, "Lg_true_mH": lg_t * 1e3, "Rg_true_Ohm": rg_t,
                "NoLoad_Lg_pred_mH": lg_no * 1e3, "NoLoad_Rg_pred_Ohm": rg_no,
                "NoLoad_Err_Lg_mH": el_no * 1e3, "NoLoad_Err_Rg_Ohm": er_no, "NoLoad_Err_Z_Ohm": ez_no,
                "WithLoad_Lg_pred_mH": lg_wi * 1e3, "WithLoad_Rg_pred_Ohm": rg_wi,
                "WithLoad_Err_Lg_mH": el_wi * 1e3, "WithLoad_Err_Rg_Ohm": er_wi, "WithLoad_Err_Z_Ohm": ez_wi,
            })

    df_res = pd.DataFrame(rows)
    print(df_res.to_string(index=False))
    for label, pfx in (("Without load", "NoLoad"), ("With load   ", "WithLoad")):
        rmse_lg = np.sqrt(np.mean(df_res[f"{pfx}_Err_Lg_mH"] ** 2))
        rmse_rg = np.sqrt(np.mean(df_res[f"{pfx}_Err_Rg_Ohm"] ** 2))
        rmse_z = np.sqrt(np.mean(df_res[f"{pfx}_Err_Z_Ohm"] ** 2))
        print(f"{label}: RMSE_Lg={rmse_lg:.4f} mH, RMSE_Rg={rmse_rg:.4f} Ohm, RMSE_Z={rmse_z:.4f} Ohm")
    return df_res


def main():
    p = argparse.ArgumentParser(description="Evaluate N common 15kV points (no-load vs with-load).")
    p.add_argument("--ml-model", default="best")
    p.add_argument("--trained-on", default="sieciowy_baza_v1")
    p.add_argument("--n-points", type=int, default=10)
    p.add_argument("--scr", type=float, default=10.0)
    args = p.parse_args()
    run_evaluation(args.ml_model, args.trained_on, args.n_points, args.scr)


if __name__ == "__main__":
    main()
