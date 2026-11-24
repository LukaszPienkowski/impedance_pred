# PLECS Batch Simulation & Grid Impedance Estimation Wrapper

Automated Python wrapper for PLECS Standalone XML-RPC simulations, HDF5 parameter sweeps, and ML grid impedance estimation ($L_g$, $R_g$) using Park ($dq0$) + VAR features and TimesFM embeddings.

## Project Structure

```text
plecs_wrapper/
├── src/
│   ├── plecs.py                 # Network registry, PLECS XML-RPC, HDF5/file I/O
│   └── ml.py                    # Park dq, resampling, VAR features, metrics, ML models
├── main.py                      # Single PLECS simulation -> TSV
├── run_sweep.py                 # Resumable grid parameter sweep -> HDF5
├── analyze_var.py               # Train VAR + Random Forest model
├── benchmark_all_var_models.py  # Benchmark VAR & TimesFM regressors (+ Optuna)
├── train_timesfm.py             # Extract TimesFM (200M) embeddings & train RF/Ridge
├── compare_models.py            # Cross-evaluate models across network sweeps
├── predict_impedance.py         # Predict (Lg, Rg) from live PLECS or HDF5
├── run_live_scenarios.py        # Raw vs normalized p.u. scenario comparison -> Excel
├── run_scenarios.py             # 10-scenario 15kV evaluation -> Excel
├── eval_10_points.py            # 10-point comparison (no-load vs with-load)
└── tests/test_core.py           # Unit & offline integration tests
```

## Setup

```bash
pip install -r requirements.txt
```

Create `.env` in the root directory and enable PLECS XML-RPC on port `1080`:

```env
PLECS_PATH="C:\Program Files\Plexim\PLECS 4.9 (64 bit)\plecs.exe"
PLECS_HOST_ADDRESS="http://localhost:1080/RPC2"
```

## Common Commands

```bash
python main.py --model sieciowy_baza_15kV_with_load_local
python run_sweep.py --model sieciowy_baza_15kV_without_load_local
python analyze_var.py --model sieciowy_baza_15kV_with_load_local
python benchmark_all_var_models.py --no-update-benchmark
python compare_models.py
python predict_impedance.py --plecs-model with_load_local --lg 3.4mH --rg "1.2 Ohm" --from-dataset
python run_live_scenarios.py --from-dataset
python run_scenarios.py
python eval_10_points.py
python -m unittest discover -s tests -v
```
