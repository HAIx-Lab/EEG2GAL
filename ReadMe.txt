This is a GitHub repository for codes developed for the study " " which is selected for presentation in BMI workshop organised at System, Man, Cybernetics conference, 2026

This code base decodes multiple continuous movement/kinetic parameters simultaneously from EEG signals recorded during the Grasp-and-Lift task in the WAY-EEG-GAL dataset (Luciw et al., 2014). For each participant's EEG recording, the pipelines extract band-power (ERDS) features, associate them with recorded kinematic channels (force, position, and joint-angle related signals), and train regression models that predict those kinematic values from EEG in a simulated pseudo-online (chunk-by-chunk) fashion.
 
Six scripts are provided. They differ along two independent axes:
 
  1) MODELING STRATEGY (regressor family)
       - LLM  -> "Transformer" sequence model (Time-Window Transformer,
                 implemented in PyTorch; despite the "LLM" filename tag,
                 this is a transformer-encoder regressor, not a language
                 model)
       - MLP  -> Multi-Layer Perceptron regressor (PyTorch)
       - PLS  -> Partial Least Squares regression (scikit-learn)
 
  2) OUTPUT STRUCTURE (how the 3 parameter groups — force, position, angle
     — are modeled)
       - Aggregate_*.py -> Trains ONE SEPARATE model per parameter
                            (each movement parameter get their own
                            model + own scalers), then concatenates the
                            three groups' predictions together at
                            evaluation time ("aggregate" of per-group
                            models).
       - Total_*.py     -> Trains a SINGLE JOINT model whose output layer
                            predicts ALL parameters (force + position +
                            angle channels) at once from a shared input
                            representation ("total"/combined output).
 
  File                 Regressor      Output structure
  -------------------  -------------  --------------------------------
  Aggregate_LLM.py      Transformer    Per-parameter models
  Aggregate_MLP.py      MLP            Per-parameter models
  Aggregate_PLS.py      PLS            Per-parameter models
  Total_LLM.py          Transformer    Single joint multi-output model
  Total_MLP.py          MLP            Single joint multi-output model
  Total_PLS.py          PLS            Single joint multi-output model
 
 
DATASET
-------
WAY-EEG-GAL (Wearable interfaces for hAnd bY-motion tracking with EEG during Grasp-And-Lift) is a publicly available dataset . Each participant's data is provided as a MATLAB .mat file containing an "hs" struct with sub-fields:
   hs.eeg.sig / hs.eeg.names        -> EEG signal matrix + channel names
   hs.kin.sig / hs.kin.names        -> kinematic (kinetic) signal matrix +
                                        channel names (forces, positions,
                                        angles, etc.)
   hs.kin.samplingrate              -> kinematic sampling rate
 
Place the participant .mat files (named so that "P<number>" appears in the filename, e.g. P1_ws1.mat) inside a single folder — this folder path is what you pass as `folder_path` to each script.

 
PIPELINE STAGES (common to all six scripts)
--------------------------------------------
1. PHASE 0 — Preprocessing (per .mat file)
   - Load EEG + kinematic signals (`load_kin_eeg_data`).
   - Select a subset of EEG channels (default motor/sensorimotor montage:
     C3, CP1, CP2, Cz, FC2, FC6, Fp1, P3, C4).
   - Min-max scale EEG, build an MNE RawArray, apply the standard 10-20
     montage.
   - Remove artifacts (eye/muscle/heart/line-noise) via ICA + ICLabel
     (`remove_artifact`).
   - Reduce EEG to principal components (PCA) for a compact feature space.
   - Compute band-limited ERDS (event-related desynchronization/
     synchronization) power features via Hilbert-transform envelope power
     in delta, theta, mu, and beta bands, relative to a baseline window
     (`extract_erds_weighted`).
   - Extract kinematic channels and split them into three parameter
     groups by name-matching: "force", "position", "angle"
     (`extract_parameter_groups` / `extract_primary_kinetic_parameters`).
 
2. PHASE 1 — Subject-Specific (SS) training
   - For each participant, ERDS features are turned into fixed-length
     sequences (sliding window, default seq_length = 50 samples).
   - Data are split into train / validation / test (80/20, then 15% of
     train held out for validation).
   - Features and targets are standardized (StandardScaler).
   - A model (Transformer / MLP / PLS, per script) is trained and
     hyperparameter-tuned per participant (and, in Aggregate_* scripts,
     per parameter group).
   - The trained model is evaluated using a pseudo-online chunked
     iterator (`PseudoOnlineBatchIterator`) that simulates streaming
     inference and measures per-chunk latency.
 
3. PHASE 2 — Subject-Independent (SI) training
   - Training/validation sequences from ALL participants are pooled
     together to train generalized model(s).
   - Each held-out participant's test sequences are then evaluated with
     the pooled model(s), again in pseudo-online fashion.
 
4. PHASE 3 — Results export
   - Per-parameter regression metrics: MSE, R², MAE (`calculate_metrics`).
   - Paired t-tests comparing predicted vs. true values per parameter
     (`perform_paired_ttest`).
   - Latency statistics (mean/std/min/max, real-time factor) for the
     pseudo-online evaluation.
   - Diagnostic plots per participant/parameter: average trajectory,
     true-vs-predicted scatter (with R²), and windowed (~15 s) averaged
     trajectory comparison.
   - Everything is written to a single Excel workbook with separate
     sheets for SS/SI metrics, averages, overall summary, t-tests, and
     latency, e.g. `transformer_per_parameter_results.xlsx`.
 
 
KEY DIFFERENCES BETWEEN THE THREE MODEL FAMILIES
--------------------------------------------------
Transformer (*_LLM.py)
  - "TimeWindowTransformer": input sequence is chunked into short
    sub-windows, projected to d_model, passed through a learned band-gate,
    pre-norm transformer encoder layers, a depthwise smoothing
    convolution, and an attention-pooling head with a weight-normalized
    output layer.
  - Trained with AdamW + OneCycle LR schedule, Huber loss, mixed-precision
    (AMP), early stopping on validation loss.
  - GPU-accelerated (uses CUDA + DataParallel if multiple GPUs are
    available); falls back to CPU.
  - Hyperparameters (d_model, nhead, layers, ffn size, dropout, lr, batch
    size) are defined in a searchable grid (`_BASE_TRANSFORMER_GRID` /
    `TRANSFORMER_HPARAM_GRID`).
 
MLP (*_MLP.py)
  - "ConfigurableMLP": a configurable feed-forward network trained the
    same way (AdamW, early stopping, GPU-capable) but without sequence
    modeling — operates on flattened/windowed feature vectors.
  - Lighter weight and faster to train than the transformer variant.
 
PLS (*_PLS.py)
  - Uses scikit-learn's `PLSRegression`.
  - Aggregate_PLS tunes the number of latent components per individual
    output parameter (grid search / CV) and fits one PLS model per
    parameter.
  - Total_PLS fits PLS with a chosen number of components against the
    full multi-output target matrix at once.
  - No GPU required; fastest and most interpretable of the three.
 
 
REQUIREMENTS
------------
Python 3.9+ with:
  numpy, scipy, pandas, scikit-learn, matplotlib, mne, mne_icalabel,
  torch (CUDA optional but recommended for *_LLM.py and *_MLP.py),
  tqdm, joblib, openpyxl (Excel writer engine)
 
Install (example):
  pip install numpy scipy pandas scikit-learn matplotlib mne mne-icalabel \
              torch tqdm joblib openpyxl
 
Note: `mne_icalabel`'s ICLabel model and MNE montage files may require a
one-time download on first run (internet access needed).
 
 
HOW TO RUN
----------
Each script has a __main__ entry point at the bottom that sets:
  - folder_path        : directory containing the participant .mat files
  - selected_channels   : list of EEG channel names to use
  - output_dir          : directory where plots + Excel results are saved
  - (Transformer scripts only) custom_erds_bands, seq_length, train_epochs,
    train_patience
 
Edit these paths/parameters for your machine, then run, e.g.:
 
    python Aggregate_LLM.py
    python Total_MLP.py
    python Aggregate_PLS.py
 
Each run will:
  1. Preprocess all .mat files found in folder_path.
  2. Train Subject-Specific models/evaluate per participant.
  3. Train Subject-Independent (pooled) models/evaluate per held-out
     participant.
  4. Save an .xlsx results workbook plus per-parameter PNG plots into
     output_dir.
 
 
OUTPUT FILES
------------
  <output_dir>/
    *_scatter.png                 - true vs. predicted scatter plots
    *_windowed15s.png             - 15-second windowed average trajectory
    *_trajectory.png              - full trajectory comparison (where
                                     generated)
    <model>_..._results.xlsx      - workbook with:
        SS_All_Metrics / SI_All_Metrics
        SS_Avg_By_Parameter (or _By_Group) / SI_Avg_By_...
        SS_Overall_Summary / SI_Overall_Summary
        SS_TTest / SI_TTest
        SS_Latency, SS_LatSummary / SI_Latency, SI_LatSummary