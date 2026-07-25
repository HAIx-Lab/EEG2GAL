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
