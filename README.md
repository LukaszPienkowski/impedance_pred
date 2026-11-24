# PLECS Batch Simulation & Grid Impedance Estimation Wrapper

This repository provides an automated Python wrapper to execute PLECS Standalone simulations via XML-RPC, conduct multi-dimensional grid parameter sweeps, and perform machine learning estimation of grid impedance ($L_g$, $R_g$) using Vector Autoregression (VAR) feature extraction and multi-output regressors (Random Forest, XGBoost, LightGBM, TimesFM).

---

## Project Structure

```text
plecs_wrapper/
├── main.py                      # Entry point for single PLECS model simulations
├── run_sweep.py                 # Resumable grid parameter sweeps (SCR, Lg, Rg) to HDF5
├── analyze_var.py               # VAR feature extraction & Random Forest model training
├── benchmark_all_var_models.py  # Multi-model VAR & TimesFM benchmark (+ Optuna tuning)
├── train_timesfm.py             # TimesFM (200M) embedding extraction & regressor training
├── compare_models.py            # Cross-dataset evaluation matrices across networks
├── predict_impedance.py         # Live PLECS or HDF5 grid impedance prediction CLI
├── run_live_scenarios.py        # Raw vs p.u. normalized evaluation on live/HDF5 scenarios
├── run_scenarios.py             # 10-scenario 15kV evaluation with Excel export
├── eval_10_points.py            # 10-point side-by-side comparison (with vs without load)
├── src/
│   ├── config.py                # Constants, network/model registries, parameter parsing
│   ├── io_utils.py              # Parameter files, TSV/CSV, and HDF5 streaming I/O
│   ├── features.py              # Resampling, Park dq0 transform, VAR feature extraction
│   ├── metrics.py               # Impedance error (|dZ|, RMSE_Z) and regression metrics
│   ├── plecs_client.py          # PLECS XML-RPC connection lifecycle & live simulation
│   ├── models.py                # Model loading, inference, training, and evaluation
│   └── utils.py                 # Backward-compatibility facade re-exporting src API
├── tests/
│   └── test_core.py             # Unit and offline integration test suite
├── models/                      # PLECS model files (.plecs) & sweep configs (.txt)
├── data/                        # HDF5 simulation sweep database files (.h5)
├── ml_models/                   # Trained models (.joblib), metrics (.txt), benchmark (.md)
├── requirements.txt             # Python dependencies
└── .env                         # Environment configuration (PLECS executable path)
```

---

## Setup & Configuration

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure PLECS Executable Path:**
   Create a `.env` file in the root directory:
   ```env
   PLECS_PATH="C:\Program Files\Plexim\PLECS 4.9 (64 bit)\plecs.exe"
   PLECS_HOST_ADDRESS="http://localhost:1080/RPC2"
   ```

3. **Enable XML-RPC in PLECS Standalone:**
   - Open PLECS Standalone.
   - Navigate to **File > PLECS Settings... > XML-RPC Interface**.
   - Enable the XML-RPC interface on port **1080**.

---

## Usage Workflow

### 1. Single Simulation Execution (`main.py`)
```bash
python main.py --model sieciowy_baza_15kV_with_load_local
```

### 2. Grid Parameter Sweeps (`run_sweep.py`)
Executes resumable grid sweeps over parameter ranges (`SCR`, `Lg`, `Rg`) from `models/{model_name}_sweep_config.txt` directly over a persistent XML-RPC connection:
```bash
python run_sweep.py --model sieciowy_baza_15kV_without_load_local
```

### 3. Model Training & Benchmarking
- Train a single VAR + Random Forest model:
  ```bash
  python analyze_var.py --model sieciowy_baza_15kV_with_load_local
  ```
- Benchmark all VAR & TimesFM regressors (pass `--tune` for Optuna CV, `--no-save-models` / `--no-update-benchmark` to skip writing artifacts):
  ```bash
  python benchmark_all_var_models.py --no-update-benchmark
  ```

### 4. Cross-Dataset Evaluation (`compare_models.py`)
Evaluates all trained models across all dataset sweeps and writes summary matrices to `ml_models/model_comparison_summary.txt`:
```bash
python compare_models.py
```

### 5. Impedance Prediction & Scenario Evaluation
- Single point prediction (live PLECS or `--from-dataset`):
  ```bash
  python predict_impedance.py --ml-model best --plecs-model with_load_local --lg 3.4mH --rg "1.2 Ohm" --from-dataset
  ```
- Raw vs per-unit normalized scenario comparison:
  ```bash
  python run_live_scenarios.py --from-dataset
  ```
- 10-scenario 15kV Excel report:
  ```bash
  python run_scenarios.py
  ```
- 10-point side-by-side comparison (`without_load_local` vs `with_load_local`):
  ```bash
  python eval_10_points.py
  ```

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```
