"""Predict grid impedance (Lg, Rg) from live PLECS simulations or HDF5 sweeps."""

import argparse
import os
import warnings

from src.ml import MODEL_ALIASES, impedance_error, load_models, predict_one, var_features
from src.plecs import NETWORKS, load_sample, parse_value, resolve_network, simulate_live


def predict(
    target_network="with_load_local",
    trained_on="sieciowy_baza_v1",
    ml_model_name="best",
    file_path=None,
    target_lg=None,
    target_rg=None,
    sample_idx=0,
    simulate=True,
    server=None,
):
    _, info = resolve_network(target_network)
    if simulate:
        if not info or not os.path.exists(info["plecs"]):
            raise FileNotFoundError(f"PLECS model not found: {target_network}")
        df, lg_t, rg_t = simulate_live(info["plecs"], target_lg, target_rg, server=server)
    else:
        data_file = file_path or (info["data"] if info and info.get("data") and os.path.exists(info["data"]) else NETWORKS["sieciowy_baza_v1"]["data"])
        df, lg_t, rg_t = load_sample(data_file, lg=target_lg, rg=target_rg, idx=sample_idx)

    feats = var_features(df)
    models, trained_key = load_models(ml_model_name, trained_on=trained_on)
    results = []

    print(f"\nNetwork: {target_network} | Model trained on: {trained_key} | Mode: {'PLECS Live' if simulate else 'HDF5'}")
    print(f"{'Model':<30} | {'Pred Lg [mH]':>12} | {'Pred Rg [Ohm]':>13} | {'Err Lg [mH]':>11} | {'Err Rg [Ohm]':>12} | {'|dZ| [Ohm]':>10}")
    print("-" * 102)

    for name, (model, scaler) in models.items():
        lg_p, rg_p = predict_one(feats, model, scaler)
        if lg_t is not None and rg_t is not None:
            el, er, ez = impedance_error(lg_t, rg_t, lg_p, rg_p)
        else:
            el = abs(lg_t - lg_p) if lg_t is not None else None
            er = abs(rg_t - rg_p) if rg_t is not None else None
            ez = None

        print(
            f"{name:<30} | {lg_p*1e3:>12.4f} | {rg_p:>13.4f} | "
            f"{f'{el*1e3:.4f}' if el is not None else 'N/A':>11} | "
            f"{f'{er:.4f}' if er is not None else 'N/A':>12} | "
            f"{f'{ez:.4f}' if ez is not None else 'N/A':>10}"
        )
        results.append({
            "Model": name, "TrainedOn": trained_key, "EvaluatedOn": target_network,
            "Lg_true_H": lg_t, "Rg_true_Ohm": rg_t, "Lg_pred_H": lg_p, "Rg_pred_Ohm": rg_p,
            "Err_Lg_H": el, "Err_Rg_Ohm": er, "Err_Z_Ohm": ez,
        })

    if lg_t is not None and rg_t is not None:
        print(f"Ground truth: Lg = {lg_t*1e3:.4f} mH, Rg = {rg_t:.4f} Ohm\n")
    return results


def main():
    p = argparse.ArgumentParser(description="Predict grid impedance (Lg, Rg) from PLECS or HDF5.")
    p.add_argument("--ml-model", "--model", default="best")
    p.add_argument("--trained-on", default="sieciowy_baza_v1")
    p.add_argument("--plecs-model", "--target-network", default="with_load_local")
    p.add_argument("--lg", default="0.0034")
    p.add_argument("--rg", default="1.2")
    p.add_argument("--from-dataset", action="store_true")
    p.add_argument("--simulate", action="store_true")
    p.add_argument("--file", default=None)
    p.add_argument("--list", action="store_true")
    args = p.parse_args()

    if args.list:
        print("Networks:", ", ".join(NETWORKS))
        print("Models  : best, all,", ", ".join(sorted(MODEL_ALIASES)))
        return

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        predict(
            target_network=args.plecs_model,
            trained_on=args.trained_on,
            ml_model_name=args.ml_model,
            file_path=args.file,
            target_lg=parse_value(args.lg),
            target_rg=parse_value(args.rg),
            simulate=not (args.from_dataset or args.file),
        )


if __name__ == "__main__":
    main()
