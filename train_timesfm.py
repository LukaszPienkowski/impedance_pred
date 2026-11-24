"""Extract TimesFM 2.5 (200M) embeddings from (Vd, Vq) and train RF / Ridge heads."""

import argparse
import glob
import os

import joblib
import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.ml import eval_metrics, load_dq_dataset

HF_GLOB = os.path.expanduser("~/.cache/huggingface/hub/models--google--timesfm-2.5-200m-pytorch/snapshots/*/model.safetensors")


def extract_embeddings(sims, model, device, batch_size=8, patch_len=32):
    n_pts = len(sims[0]["Vd"])
    pad = int(np.ceil(n_pts / patch_len) * patch_len)
    out = []

    with torch.no_grad():
        for i in range(0, len(sims), batch_size):
            batch = sims[i : i + batch_size]
            B = len(batch)
            vd = np.zeros((B, pad), dtype=np.float32)
            vq = np.zeros((B, pad), dtype=np.float32)
            mask = np.zeros((B, pad), dtype=np.float32)
            for b, df in enumerate(batch):
                vd[b, :n_pts], vq[b, :n_pts], mask[b, :n_pts] = df["Vd"].values, df["Vq"].values, 1.0

            m_t = torch.from_numpy(mask).to(device).view(B, -1, patch_len)
            (_, e_vd, _, _), _ = model.forward(torch.from_numpy(vd).to(device).view(B, -1, patch_len), m_t)
            (_, e_vq, _, _), _ = model.forward(torch.from_numpy(vq).to(device).view(B, -1, patch_len), m_t)

            out.append(np.hstack([
                e_vd.mean(1).cpu().numpy(), e_vq.mean(1).cpu().numpy(),
                e_vd[:, -1].cpu().numpy(), e_vq[:, -1].cpu().numpy(),
            ]))
    return np.vstack(out)


def main():
    p = argparse.ArgumentParser(description="Train RF & Ridge on TimesFM embeddings.")
    p.add_argument("--dataset", default="data/sieciowy_baza_v1_sweep.h5")
    p.add_argument("--checkpoint-dir", default=None)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    stem = os.path.splitext(os.path.basename(args.dataset))[0].removesuffix("_sweep")
    cache = f"ml_models/timesfm_embeddings_{stem}.joblib"

    if os.path.exists(cache):
        d = joblib.load(cache)
        X, y = d["features"], d["targets"]
    else:
        weights = os.path.join(args.checkpoint_dir, "model.safetensors") if args.checkpoint_dir else next(iter(sorted(glob.glob(HF_GLOB), reverse=True)), None)
        if not weights or not os.path.exists(weights):
            raise SystemExit("TimesFM model.safetensors not found. Pass --checkpoint-dir.")

        from timesfm.timesfm_2p5 import timesfm_2p5_torch
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        tfm = timesfm_2p5_torch.TimesFM_2p5_200M_torch_module()
        tfm.load_checkpoint(weights)
        tfm.to(device).eval()

        sims = load_dq_dataset(args.dataset)
        X = extract_embeddings(sims, tfm, device, batch_size=args.batch_size)
        y = np.array([[df["Lg"].iloc[0], df["Rg"].iloc[0]] for df in sims])
        os.makedirs("ml_models", exist_ok=True)
        joblib.dump({"features": X, "targets": y}, cache)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=args.seed)
    scaler = StandardScaler()
    X_tr_s, X_te_s = scaler.fit_transform(X_tr), scaler.transform(X_te)

    rf = RandomForestRegressor(n_estimators=100, random_state=args.seed).fit(X_tr_s, y_tr)
    ridge = Ridge(alpha=1.0).fit(X_tr_s, y_tr)

    res = {}
    for label, model in (("TimesFM + RF", rf), ("TimesFM + Ridge", ridge)):
        m = eval_metrics(y_te, model.predict(X_te_s))
        res[label] = m
        print(f"{label:16s} | RMSE_Lg={m['Lg']['RMSE']*1e3:.4f} mH | RMSE_Rg={m['Rg']['RMSE']:.6f} Ohm | RMSE_Z={m['Z']['RMSE']:.6f} Ohm")

    save_path = f"ml_models/{stem}_timesfm_rf_model.joblib"
    joblib.dump({"regressor": rf, "scaler": scaler, "metrics_rf": res["TimesFM + RF"], "metrics_ridge": res["TimesFM + Ridge"]}, save_path)
    print(f"[OK] Saved {save_path}")


if __name__ == "__main__":
    main()
