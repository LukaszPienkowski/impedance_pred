"""TimesFM (Google Foundation Model) Feature Extraction & Impedance Prediction.

Extracts transformer embeddings from Google's TimesFM 2.5 (200M) for voltage
signals (Vd, Vq) and trains regression heads (Random Forest, Ridge) to estimate
grid impedance parameters (Lg, Rg).
"""

from __future__ import annotations

import argparse
import glob
import os
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import DEFAULT_ML_MODELS_DIR
from src.features import load_and_resample
from src.metrics import compute_regression_metrics

DEFAULT_HF_SNAPSHOT_PATTERN = os.path.expanduser(
    "~/.cache/huggingface/hub/models--google--timesfm-2.5-200m-pytorch/snapshots/*"
)


def find_timesfm_weights(checkpoint_dir: str | None = None) -> str | None:
    """Locates model.safetensors in `checkpoint_dir` or the local HuggingFace cache."""
    if checkpoint_dir:
        candidate = os.path.join(checkpoint_dir, "model.safetensors")
        return candidate if os.path.exists(candidate) else None

    for snap_dir in sorted(glob.glob(DEFAULT_HF_SNAPSHOT_PATTERN), reverse=True):
        candidate = os.path.join(snap_dir, "model.safetensors")
        if os.path.exists(candidate):
            return candidate
    return None


def get_timesfm_embeddings(
    sims: list[pd.DataFrame],
    model: Any,
    device: str | torch.device = "cpu",
    batch_size: int = 16,
    patch_len: int = 32,
) -> np.ndarray:
    """Extracts mean-pooled and final-patch hidden state embeddings for Vd and Vq."""
    model.eval()
    all_embeddings = []

    n_pts = len(sims[0]["Vd"])
    padded_len = int(np.ceil(n_pts / patch_len) * patch_len)
    print(
        f"Extracting TimesFM embeddings: {len(sims)} simulations, "
        f"{n_pts} pts -> padded to {padded_len} pts..."
    )
    t0 = time.time()

    with torch.no_grad():
        for i in range(0, len(sims), batch_size):
            batch_sims = sims[i : i + batch_size]
            batch_n = len(batch_sims)

            vd_mat = np.zeros((batch_n, padded_len), dtype=np.float32)
            vq_mat = np.zeros((batch_n, padded_len), dtype=np.float32)
            mask_mat = np.zeros((batch_n, padded_len), dtype=np.float32)

            for b_idx, df in enumerate(batch_sims):
                vd_mat[b_idx, :n_pts] = df["Vd"].values
                vq_mat[b_idx, :n_pts] = df["Vq"].values
                mask_mat[b_idx, :n_pts] = 1.0

            vd_patched = torch.from_numpy(vd_mat).to(device).view(batch_n, -1, patch_len)
            vq_patched = torch.from_numpy(vq_mat).to(device).view(batch_n, -1, patch_len)
            mask_patched = torch.from_numpy(mask_mat).to(device).view(batch_n, -1, patch_len)

            (_, emb_vd, _, _), _ = model.forward(vd_patched, mask_patched)
            (_, emb_vq, _, _), _ = model.forward(vq_patched, mask_patched)

            pool_vd = emb_vd.mean(dim=1).cpu().numpy()
            pool_vq = emb_vq.mean(dim=1).cpu().numpy()
            last_vd = emb_vd[:, -1, :].cpu().numpy()
            last_vq = emb_vq[:, -1, :].cpu().numpy()

            all_embeddings.append(np.hstack([pool_vd, pool_vq, last_vd, last_vq]))

            done = i + batch_n
            if done % 20 == 0 or done == len(sims):
                print(f"  Processed {done}/{len(sims)} samples in {time.time() - t0:.1f}s")

    features = np.vstack(all_embeddings)
    print(f"[OK] Extracted features shape: {features.shape} (dim={features.shape[1]})")
    return features


def _print_metrics(y_true: np.ndarray, y_pred: np.ndarray, model_label: str) -> dict[str, float]:
    metrics = compute_regression_metrics(y_true, y_pred)
    rmse_lg, mae_lg = metrics["Lg"]["RMSE"], metrics["Lg"]["MAE"]
    rmse_rg, mae_rg = metrics["Rg"]["RMSE"], metrics["Rg"]["MAE"]
    rmse_z = metrics["Z"]["RMSE"]

    print(f"\n==================== {model_label} ====================")
    print(
        f"Lg: RMSE = {rmse_lg:.6e} H ({rmse_lg * 1e3:.4f} mH), "
        f"MAE = {mae_lg:.6e} H ({mae_lg * 1e3:.4f} mH)"
    )
    print(f"Rg: RMSE = {rmse_rg:.6f} Ohm, MAE = {mae_rg:.6f} Ohm")
    print(f"Zg (Complex Module @ 50Hz): RMSE_Z = {rmse_z:.6f} Ohm")
    return {
        "RMSE_Lg": rmse_lg,
        "MAE_Lg": mae_lg,
        "RMSE_Rg": rmse_rg,
        "MAE_Rg": mae_rg,
        "RMSE_Z": rmse_z,
    }


def run_timesfm_benchmark(
    dataset_path: str = "data/sieciowy_baza_v1_sweep.h5",
    checkpoint_dir: str | None = None,
    batch_size: int = 8,
    seed: int = 42,
) -> None:
    dataset_stem = os.path.splitext(os.path.basename(dataset_path))[0].removesuffix("_sweep")
    cache_file = os.path.join(DEFAULT_ML_MODELS_DIR, f"timesfm_embeddings_{dataset_stem}.joblib")

    print("=========================================================")
    print("  GOOGLE TimesFM (200M) IMPEDANCE ESTIMATION BENCHMARK")
    print("=========================================================\n")

    if os.path.exists(cache_file):
        print(f"-> Loading cached TimesFM embeddings from: {cache_file}")
        cached = joblib.load(cache_file)
        X, y = cached["features"], cached["targets"]
    else:
        weights_path = find_timesfm_weights(checkpoint_dir)
        if not weights_path:
            print("[ERROR] TimesFM weights (model.safetensors) not found. Specify --checkpoint-dir.")
            return

        print("-> Loading TimesFM PyTorch Module...")
        from timesfm.timesfm_2p5 import timesfm_2p5_torch

        model = timesfm_2p5_torch.TimesFM_2p5_200M_torch_module()
        model.load_checkpoint(weights_path)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval()
        print(f"[OK] TimesFM 2.5 (200M) loaded successfully on {device}!\n")

        print(f"-> Loading dataset from: {dataset_path}")
        all_sims = load_and_resample(dataset_path)
        if not all_sims:
            print("[ERROR] Failed to load simulations.")
            return

        print("\n-> Extracting TimesFM representations...")
        X = get_timesfm_embeddings(all_sims, model, device=device, batch_size=batch_size)
        y = np.array([[df["Lg"].iloc[0], df["Rg"].iloc[0]] for df in all_sims])
        os.makedirs(DEFAULT_ML_MODELS_DIR, exist_ok=True)
        joblib.dump({"features": X, "targets": y}, cache_file)
        print(f"[OK] Cached TimesFM embeddings saved to {cache_file}")

    train_idx, test_idx = train_test_split(np.arange(len(X)), test_size=0.2, random_state=seed)
    print(f"Total samples: {len(X)} (Train: {len(train_idx)}, Test: {len(test_idx)})")

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X[train_idx])
    X_test_s = scaler.transform(X[test_idx])
    y_train, y_test = y[train_idx], y[test_idx]

    print("\n-> Training Random Forest Regressor on TimesFM embeddings...")
    rf = RandomForestRegressor(n_estimators=100, random_state=seed)
    rf.fit(X_train_s, y_train)
    y_pred_rf = rf.predict(X_test_s)

    print("-> Training Ridge Regressor on TimesFM embeddings...")
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train_s, y_train)
    y_pred_ridge = ridge.predict(X_test_s)

    print(f"\n--- TEST EVALUATION RESULTS (Dataset: {dataset_stem}) ---")
    res_rf = _print_metrics(y_test, y_pred_rf, "TimesFM (200M) + Random Forest")
    res_ridge = _print_metrics(y_test, y_pred_ridge, "TimesFM (200M) + Ridge")

    save_path = os.path.join(DEFAULT_ML_MODELS_DIR, f"{dataset_stem}_timesfm_rf_model.joblib")
    os.makedirs(DEFAULT_ML_MODELS_DIR, exist_ok=True)
    joblib.dump(
        {
            "regressor": rf,
            "scaler": scaler,
            "metrics_rf": res_rf,
            "metrics_ridge": res_ridge,
        },
        save_path,
    )
    print(f"\n[OK] Model and metrics saved to: {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract TimesFM embeddings and train regressors.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/sieciowy_baza_v1_sweep.h5",
        help="Path to HDF5 sweep dataset",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Optional directory containing TimesFM model.safetensors",
    )
    parser.add_argument("--batch-size", type=int, default=8, help="Embedding extraction batch size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    run_timesfm_benchmark(
        dataset_path=args.dataset,
        checkpoint_dir=args.checkpoint_dir,
        batch_size=args.batch_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
