# PLECS Batch Simulation & Grid Impedance Estimation Wrapper

This repository provides an automated Python wrapper to execute PLECS Standalone simulations via XML-RPC, conduct multi-dimensional grid parameter sweeps, and perform machine learning estimation of grid impedance ($L_g$, $R_g$) using Vector Autoregression (VAR) feature extraction and Multi-Output Random Forest regressors.

---

## Project Structure

```text
plecs_wrapper/
├── main.py              # Entry point for single PLECS model simulations
├── run_sweep.py          # Script for grid parameter sweeps (SCR, Lg, Rg)
├── analyze_var.py        # Script for VAR feature extraction & model training
├── predict_impedance.py  # Script for predicting Lg/Rg from simulation runs
├── compare_models.py     # Script for cross-evaluating models across datasets
├── src/
│   ├── utils.py         # Core helpers: XML-RPC, HDF5 I/O, Park dq transform, VAR analysis
│   └── __init__.py
├── models/              # PLECS model files (.plecs) & parameter sweep configs (.txt)
├── data/                # HDF5 simulation sweep database files (.h5)
├── ml_models/           # Trained models (.joblib), metrics (.txt), and comparison reports (.md)
├── requirements.txt     # Python dependencies
└── .env                 # Environment configuration (PLECS executable path)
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
Simulates a specific `.plecs` model with custom or default parameter configurations:
```bash
python main.py --model sieciowy_baza_15kV_with_load_local
```

### 2. Grid Parameter Sweeps (`run_sweep.py`)
Executes full grid sweeps over specified parameter ranges (`SCR`, `Lg`, `Rg`) reading from `models/{model_name}_sweep_config.txt`:
```bash
python run_sweep.py --model sieciowy_baza_15kV_with_load_local
```

### 3. Model Training (`analyze_var.py`)
Loads simulation sweeps from `data/{model_name}_sweep.h5`, resamples $3$-phase signals at $10\text{ kHz}$, applies Park ($dq0$) transformation, extracts 42 VAR features ($p=10$), fits a Random Forest regressor for target parameters ($L_g$, $R_g$), and saves trained models and metrics to `ml_models/`:
```bash
python analyze_var.py --model sieciowy_baza_15kV_with_load_local
```

### 4. Cross-Dataset Evaluation (`compare_models.py`)
Evaluates all trained models across all dataset sweeps (using 20% test splits for self-dataset evaluations) and outputs plain text and Markdown comparison tables:
```bash
python compare_models.py
```

### 5. Impedance Prediction (`predict_impedance.py`)
Predicts grid parameters ($L_g$, $R_g$) for a specific simulation output file (`.txt`) or HDF5 sweep dataset (`.h5`):
```bash
python predict_impedance.py --model sieciowy_baza_v1 --file data/sieciowy_baza_v1_sweep.h5
```

---

## Evaluation Metrics

Evaluation reports compare model performance using:
- **RMSE (Root Mean Squared Error)**: Measures magnitude of prediction error in physical units ($\text{H}$ for $L_g$, $\Omega$ for $R_g$).
- **MAE (Mean Absolute Error)**: Average absolute deviation from ground truth.
- **MAE % (Relative to Mean)**: MAE normalized by target mean ($\frac{\text{MAE}}{\bar{y}} \times 100\%$).
- **MAE % (Relative to Range)**: MAE normalized by parameter sweep range ($\frac{\text{MAE}}{\max(y) - \min(y)} \times 100\%$).

All comparative results are saved to [`ml_models/model_comparison_summary.md`](ml_models/model_comparison_summary.md).

---

## Data Storage & Memory Optimization

- **Streaming HDF5 Storage**: Sweeps stream directly into HDF5 datasets compressed with `gzip` (level 4).
- **Disk-Level Slicing**: Data loading functions in `src/utils.py` slice the final $0.15\text{s}$ time window directly from disk, preventing `MemoryError` issues and drastically reducing RAM usage.
