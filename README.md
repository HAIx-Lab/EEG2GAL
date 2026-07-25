# Decoding Continuous Kinematics from EEG (WAY-EEG-GAL Dataset)

This repository contains code developed for decoding multiple continuous movement/kinetic parameters simultaneously from EEG signals recorded during the Grasp-and-Lift task in the **WAY-EEG-GAL dataset** (*Luciw et al., 2014*). The study is selected for presentation in the **BMI Workshop at the IEEE System, Man, Cybernetics (SMC) Conference, 2026**.

---

## Overview

For each participant's EEG recording, the pipeline performs the following end-to-end workflow:
1. **Feature Extraction**: Extracts event-related desynchronization/synchronization (ERDS) band-power features.
2. **Channel Association**: Associates ERDS features with recorded kinematic channels (*force, position, and joint-angle related signals*).
3. **Regression Modeling**: Trains regression models to predict continuous kinematic values from EEG in a simulated pseudo-online (chunk-by-chunk) fashion.

---

## Repository Structure & Model Matrix

Six core scripts are provided, categorized along two independent architectural axes:

### 1. Modeling Strategy (Regressor Family)
* **LLM (`*_LLM.py`)**: Time-Window Transformer sequence model (implemented in PyTorch; despite the "LLM" filename tag, this is a **Transformer-encoder regressor**, not a language model).
* **MLP (`*_MLP.py`)**: Multi-Layer Perceptron regressor (PyTorch).
* **PLS (`*_PLS.py`)**: Partial Least Squares regression (scikit-learn).

### 2. Output Structure
* **`Aggregate_*.py`**: Trains **one separate model per parameter** (each movement parameter receives its own model and scalers), then concatenates predictions across the three parameter groups at evaluation time.
* **`Total_*.py`**: Trains a **single joint model** whose output layer predicts all parameters (*force + position + angle channels*) simultaneously from a shared input representation.

### Script Overview Matrix

| File Name | Regressor Family | Output Structure | Description |
| :--- | :--- | :--- | :--- |
| `Aggregate_LLM.py` | Transformer | Per-parameter models | Separate Transformer models for each kinetic parameter |
| `Aggregate_MLP.py` | MLP | Per-parameter models | Separate MLP regressors per kinetic parameter |
| `Aggregate_PLS.py` | PLS | Per-parameter models | Individual PLS models with tuned components per parameter |
| `Total_LLM.py` | Transformer | Single joint multi-output | Multi-output Transformer predicting all channels simultaneously |
| `Total_MLP.py` | MLP | Single joint multi-output | Multi-output MLP model for combined kinematic prediction |
| `Total_PLS.py` | PLS | Single joint multi-output | Joint PLS regression across the complete target matrix |

---

## Dataset Description

The pipeline utilizes the **WAY-EEG-GAL** (*Wearable interfaces for hAnd bY-motion tracking with EEG during Grasp-And-Lift*) dataset.

* **Data Format**: MATLAB `.mat` files containing an `hs` struct:
  * `hs.eeg.sig` / `hs.eeg.names`: EEG signal matrix and corresponding channel labels.
  * `hs.kin.sig` / `hs.kin.names`: Kinematic/kinetic signal matrix and labels (*forces, positions, angles*).
  * `hs.kin.samplingrate`: Kinematic signal sampling rate.
* **File Naming**: Participant files must follow the pattern `P<number>*.mat` (e.g., `P1_ws1.mat`) and be stored in a single folder supplied via `folder_path`.

---

## Pipeline Stages

```
   ┌────────────────────────────────────────────────────────┐
   │ Phase 0: Preprocessing & Feature Extraction             │
   │ (EEG Band Power / ERDS + Kinematic Channel Grouping)   │
   └───────────────────────────┬────────────────────────────┘
                               │
               ┌───────────────┴───────────────┐
               ▼                               ▼
   ┌───────────────────────┐       ┌───────────────────────┐
   │ Phase 1: Subject-     │       │ Phase 2: Subject-     │
   │ Specific (SS) Model   │       │ Independent (SI)      │
   │ Training & Eval       │       │ Pooled Training & Eval│
   └───────────┬───────────┘       └───────────┬───────────┘
               │                               │
               └───────────────┬───────────────┘
                               ▼
   ┌────────────────────────────────────────────────────────┐
   │ Phase 3: Results & Diagnostic Export                   │
   │ (Metrics, Excel Summaries, Trajectory/Scatter Plots)  │
   └────────────────────────────────────────────────────────┘
```

### 1. Phase 0 — Preprocessing (Per `.mat` File)
* **Signal Loading**: EEG and kinematic signals are loaded via `load_kin_eeg_data`.
* **Channel Selection**: Selects motor/sensorimotor montage (`C3`, `CP1`, `CP2`, `Cz`, `FC2`, `FC6`, `Fp1`, `P3`, `C4`).
* **Normalization & Montage**: EEG is min-max scaled, formatted into an MNE `RawArray`, and mapped to standard 10-20 montage locations.
* **Artifact Removal**: Eye, muscle, heart, and line-noise artifacts are identified and removed using ICA + ICLabel (`remove_artifact`).
* **Dimensionality Reduction**: Principal Component Analysis (PCA) is applied to reduce feature dimensionality.
* **ERDS Feature Extraction**: Hilbert-transform envelope power is computed for $\delta$, $	heta$, $\mu$, and $ eta$ frequency bands relative to a baseline window (`extract_erds_weighted`).
* **Target Categorization**: Kinematic channels are parsed into three primary groups via string matching: **Force**, **Position**, and **Angle** (`extract_parameter_groups`).

### 2. Phase 1 — Subject-Specific (SS) Training
* **Sequence Framing**: ERDS features are converted into fixed-length sliding windows (default `seq_length = 50`).
* **Data Splitting**: Partitioned into **Train / Validation / Test** (80/20 train-test split, with 15% of training data held out for validation).
* **Scaling**: Input features and output target variables are scaled using `StandardScaler`.
* **Model Fitting**: Models are trained and hyperparameter-tuned per participant (and per parameter group in `Aggregate_*` scripts).
* **Pseudo-Online Evaluation**: Simulated streaming inference using `PseudoOnlineBatchIterator` to evaluate chunk-by-chunk latency and performance.

### 3. Phase 2 — Subject-Independent (SI) Training
* **Data Pooling**: Training/validation sequences from all participants are pooled together to train generalized models.
* **Cross-Subject Generalization**: Each held-out subject is evaluated using the pooled model under pseudo-online evaluation rules.

### 4. Phase 3 — Results Export
* **Regression Metrics**: Computes MSE, $R^2$, and MAE (`calculate_metrics`).
* **Statistical Tests**: Runs paired t-tests comparing predicted vs. ground-truth trajectories (`perform_paired_ttest`).
* **Latency Benchmarks**: Logs per-chunk latency stats (mean, std, min, max, real-time factor).
* **Visual Diagnostics**: Generates average trajectory plots, true-vs-predicted scatter plots with $R^2$ overlays, and 15-second windowed trajectory comparisons.
* **Excel Workbook Export**: Consolidated exported results saved into structured workbooks containing dedicated sheets for SS/SI metrics, statistical t-tests, latency summaries, and group averages.

---

## Detailed Model Architectures

### 1. Transformer / Time-Window Transformer (`*_LLM.py`)
* **Architecture**: Input sequences are windowed into short sub-blocks, projected to `d_model`, processed via a dynamic band-gate mechanism, pre-norm Transformer encoder layers, depthwise 1D convolution smoothing, and an attention-pooling output head.
* **Optimization**: AdamW optimizer paired with `OneCycleLR` scheduling, Huber loss criterion, and Automatic Mixed Precision (AMP). Early stopping is triggered based on validation loss.
* **Hardware Acceleration**: CUDA/Multi-GPU support (`DataParallel`) with standard CPU fallback.

### 2. Multi-Layer Perceptron (`*_MLP.py`)
* **Architecture**: Deep fully-connected feed-forward network operating on windowed/flattened feature representations.
* **Optimization**: AdamW, early stopping, and GPU acceleration. Provides a lightweight, computationally efficient neural alternative to Transformers.

### 3. Partial Least Squares (`*_PLS.py`)
* **Architecture**: Built on `scikit-learn`'s `PLSRegression`.
  * `Aggregate_PLS.py` tunes latent component counts independently for each target variable using cross-validation.
  * `Total_PLS.py` fits a joint PLS decomposition over the full multi-output matrix.
* **Characteristics**: Fast, deterministic, non-GPU execution offering baseline interpretability.

---

## Installation & Setup

### Requirements
* Python 3.9+
* Required packages: `numpy`, `scipy`, `pandas`, `scikit-learn`, `matplotlib`, `mne`, `mne-icalabel`, `torch`, `tqdm`, `joblib`, `openpyxl`

### Environment Setup
```bash
pip install numpy scipy pandas scikit-learn matplotlib mne mne-icalabel torch tqdm joblib openpyxl
```

> **Note**: On the initial execution, `mne_icalabel` and MNE montage definitions may automatically download standard weights and mapping files (requires an active internet connection).

---

## How to Run

1. Open the script you want to execute (e.g., `Aggregate_LLM.py`, `Total_MLP.py`, or `Aggregate_PLS.py`).
2. Update the main configuration block at the bottom of the script:
   ```python
   folder_path = "/path/to/WAY_EEG_GAL_mat_files"
   selected_channels = ['C3', 'CP1', 'CP2', 'Cz', 'FC2', 'FC6', 'Fp1', 'P3', 'C4']
   output_dir = "./results_output"
   ```
3. Run the script from the terminal:
   ```bash
   python Aggregate_LLM.py
   ```

---

## Output Structure

Upon execution, the configured `output_dir` will contain:

```text
output_dir/
├── <Subject>_<Parameter>_scatter.png          # Ground truth vs predicted scatter plots
├── <Subject>_<Parameter>_windowed15s.png      # 15-second windowed trajectory comparisons
├── <Subject>_<Parameter>_trajectory.png       # Complete predicted vs true trajectory plots
└── <model>_results.xlsx                       # Excel workbook containing:
    ├── SS_All_Metrics / SI_All_Metrics       # Detailed per-subject results
    ├── SS_Avg_By_Parameter / SI_Avg_By_...   # Aggregated metrics per kinetic variable
    ├── SS_Overall_Summary / SI_Overall_Summary # Summary tables across all benchmarks
    ├── SS_TTest / SI_TTest                   # Statistical significance tests
    └── SS_Latency / SS_LatSummary             # Pseudo-online execution time & latency
```
