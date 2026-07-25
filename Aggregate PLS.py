
import scipy.io
import numpy as np
import mne
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.decomposition import PCA
import re
from mne.preprocessing import ICA
from mne_icalabel import label_components
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
import time
from tqdm import tqdm
from collections import defaultdict
from joblib import Parallel, delayed
warnings.filterwarnings('ignore')

from scipy.stats import ttest_rel

# ============================================================================
# CONSTANTS
# ============================================================================
PATIENCE     = 4     # early-stop patience in CV component search
N_JOBS_CV    = -1    # parallel workers for CV tuning (-1 = all cores)

DEFAULT_ERDS_BANDS = [
    (0.5, 4, 1.0, 'delta'), (4, 8, 2.5, 'theta'),
    (8, 12, 3.0, 'mu'),     (13, 30, 1.0, 'beta'),
]

# ============================================================================
# PSEUDO-ONLINE BATCH ITERATOR
# ============================================================================
class PseudoOnlineBatchIterator:
    def __init__(self, data, chunk_size=100, participant_id=None):
        self.data           = data
        self.chunk_size     = chunk_size
        self.participant_id = participant_id
        self.n_samples      = data.shape[0]
        self.n_batches      = int(np.ceil(self.n_samples / chunk_size))
        self._latencies     = []

    def __iter__(self):
        label = f'P{self.participant_id}' if self.participant_id is not None else 'pseudo-online'
        pbar  = tqdm(range(0, self.n_samples, self.chunk_size),
                     total=self.n_batches, desc=f'Pseudo-online [{label}]', unit='batch')
        for bs in pbar:
            chunk   = self.data[bs: bs + self.chunk_size]
            t0      = time.perf_counter()
            yield bs // self.chunk_size, chunk
            latency = time.perf_counter() - t0
            self._latencies.append(latency)
            pbar.set_postfix(latency_ms=f'{latency*1000:.2f}',
                             avg_ms=f'{np.mean(self._latencies)*1000:.2f}')

    @property
    def latencies(self):
        return list(self._latencies)

# ============================================================================
# HELPERS
# ============================================================================
def flatten_nested_list(nl):
    flat = []
    for item in nl:
        flat.extend(flatten_nested_list(item)) if isinstance(item, (list, np.ndarray)) \
            else flat.append(item)
    return flat

def clean_name(name):
    return name.strip().replace('\u200b', '').replace('\u00a0', '').upper()

def sanitize_array(arr, clip=1e6):
    arr = np.asarray(arr, dtype=np.float64)
    return np.clip(np.nan_to_num(arr, nan=0., posinf=clip, neginf=-clip), -clip, clip)

def temporal_smooth(X, win=5):
    kernel = np.ones(win, dtype=float) / win
    return np.apply_along_axis(
        lambda m: np.convolve(m, kernel, mode='same'), axis=1, arr=X)

# ============================================================================
# DATA LOADING
# ============================================================================
def load_kin_eeg_data(mat_file):
    mat = scipy.io.loadmat(mat_file)
    if 'hs' not in mat: return [None] * 6
    hs = mat['hs'][0, 0]
    if 'kin' not in hs.dtype.names or 'eeg' not in hs.dtype.names: return [None] * 6
    kin = hs['kin'][0, 0]
    if 'sig' not in kin.dtype.names or 'names' not in kin.dtype.names: return [None] * 6
    kin_data  = kin['sig']
    kin_names = [str(n).strip() for n in flatten_nested_list(kin['names'])]
    kin_sfreq = float(kin['samplingrate'][0, 0]) if 'samplingrate' in kin.dtype.names else 500
    eeg = hs['eeg'][0, 0]
    if 'sig' not in eeg.dtype.names or 'names' not in eeg.dtype.names: return [None] * 6
    return (kin_data, eeg['sig'], 500, kin_names,
            [str(n).strip() for n in flatten_nested_list(eeg['names'])], kin_sfreq)

def extract_participant_id(mat_file):
    m = re.search(r'P(\d+)', Path(mat_file).stem)
    return int(m.group(1)) if m else None

def remove_artifact(raw, n_components=9):
    ica = ICA(n_components=n_components, random_state=97, max_iter=800)
    rf  = raw.copy().filter(l_freq=1.0, h_freq=None)
    ica.fit(rf)
    ic  = label_components(rf, ica, 'iclabel')
    ica.exclude = [i for i, l in enumerate(ic['labels'])
                   if l in ['eye', 'muscle', 'heart', 'line_noise']]
    return ica.apply(raw.copy())

def load_and_preprocess_data(eeg_data, eeg_names, sfreq, selected_channels=None, n_pca=9):
    if not selected_channels: selected_channels = eeg_names
    ca  = [clean_name(c) for c in eeg_names]
    cs  = [clean_name(c) for c in selected_channels]
    idx = [i for i, c in enumerate(ca) if c in cs]
    sel = MinMaxScaler(feature_range=(0, 1)).fit_transform(eeg_data[:, idx])
    raw = mne.io.RawArray(sel.T,
          mne.create_info([eeg_names[i] for i in idx], sfreq, 'eeg'))
    raw.set_montage(mne.channels.make_standard_montage('standard_1020'), on_missing='ignore')
    remove_artifact(raw)
    pc = PCA(n_components=n_pca).fit_transform(sel)
    return mne.io.RawArray(pc.T,
           mne.create_info([f'PC{i+1}' for i in range(n_pca)], sfreq, 'eeg')), None, None

def extract_erds(eeg_data, sfreq, baseline_period=(0, 0.1), band=None):
    from scipy.signal import hilbert

    if band is None:
        band = DEFAULT_ERDS_BANDS                             

    low, high = band                                     
    bl        = int(baseline_period[1] * sfreq)

    f         = mne.filter.filter_data(eeg_data, sfreq, low, high, verbose=False)
    power     = np.abs(hilbert(f, axis=1)) ** 2          
    b         = np.mean(power[:, :bl], axis=1, keepdims=True)
    b         = np.where(b < 1e-30, 1e-30, b)

    return (power - b) / b                               
def extract_weighted_erds(eeg_data, sfreq, bands, weights=None, baseline_period=(0,0.1)):
    if weights is None:
        weights = np.ones(len(bands)) / len(bands)

    weights = np.asarray(weights, dtype=float)   # convert first
    weights = weights / weights.sum()            # then normalize

    weighted = None
    for band, w in zip(bands, weights):
        e = extract_erds(eeg_data, sfreq, baseline_period, band)
        weighted = w * e if weighted is None else weighted + w * e
    return weighted

def extract_primary_kinetic_parameters(kin_data, kin_names):
    kin_upper = [n.upper() for n in kin_names]
    force_idx, pos_idx, ang_idx = [], [], []
    force_ch,  pos_ch,  ang_ch  = [], [], []
    for i, name in enumerate(kin_upper):
        if 'FORCE' in name or 'F_' in name or (name.startswith('F') and len(name) <= 3):
            force_idx.append(i); force_ch.append(kin_names[i])
        elif 'POSITION' in name or 'POS' in name or any(x in name for x in ['X_', 'Y_', 'Z_']):
            pos_idx.append(i);   pos_ch.append(kin_names[i])
        elif 'ANGLE' in name or 'THETA' in name or 'ROT' in name:
            ang_idx.append(i);   ang_ch.append(kin_names[i])
    parts, names = [], []
    if force_idx: parts.append(kin_data[:, force_idx]); names.extend(force_ch)
    if pos_idx:   parts.append(kin_data[:, pos_idx]);   names.extend(pos_ch)
    if ang_idx:
        parts.append(kin_data[:, ang_idx]); names.extend(ang_ch)
    else:
        ns = parts[0].shape[0] if parts else kin_data.shape[0]
        parts.append(np.zeros((ns, 1))); names.append('AngleEstimate')
    primary_data = np.concatenate(parts, axis=1) if parts else np.zeros((kin_data.shape[0], 0))
    return primary_data, names

# ============================================================================
# FEATURE PREPARATION — randomised SVD PCA
# ============================================================================
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
from sklearn.preprocessing import StandardScaler


def prepare_pls_features(X_train, X_test, n_pca_whiten=10):
    """
    Feature pipeline:
    Impute → Whitening PCA → Dimensionality PCA → StandardScaler
    """

    # -------------------------------------------------
    # 1) Impute
    # -------------------------------------------------
    imputer = SimpleImputer(strategy='mean')
    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp  = imputer.transform(X_test)

    # -------------------------------------------------
    # 2) Whitening PCA
    # -------------------------------------------------
    whitener = PCA(
        n_components=min(n_pca_whiten, X_train_imp.shape[1]),
        whiten=True,
        svd_solver='full',
        random_state=42
    )

    X_train_white = whitener.fit_transform(X_train_imp)
    X_test_white  = whitener.transform(X_test_imp)

    # -------------------------------------------------
    # 3) Dimensionality PCA (keep 95% variance)
    # -------------------------------------------------
    pca_pls = PCA(
        n_components=0.95,
        svd_solver='full',
        random_state=42
    )

    X_train_pca = pca_pls.fit_transform(X_train_white)
    X_test_pca  = pca_pls.transform(X_test_white)

    # -------------------------------------------------
    # 4) Scaling for PLS
    # -------------------------------------------------
    x_scaler = StandardScaler()
    X_train_scaled = x_scaler.fit_transform(X_train_pca)
    X_test_scaled  = x_scaler.transform(X_test_pca)

    return X_train_scaled, X_test_scaled, whitener, pca_pls, x_scaler
# ============================================================================
# PER-PARAMETER TUNING
# ============================================================================
def _cv_score_for_nc(nc, X_tr, y_col, cv_folds):
    pls    = PLSRegression(n_components=nc, scale=False, max_iter=500, tol=1e-6)
    scores = cross_val_score(pls, X_tr, y_col.reshape(-1, 1),
                             cv=cv_folds, scoring='neg_mean_squared_error', n_jobs=1)
    return nc, -scores.mean()

def tune_pls_for_one_param(X_tr, y_col, param_name, cv=5, patience=PATIENCE):
    """
    Tune n_components for a single output column (1-D y).
    Returns: (fitted PLSRegression, best_nc, best_mse, y_scaler)
    """
    y_sc   = StandardScaler()
    y_s    = y_sc.fit_transform(y_col.reshape(-1, 1)).ravel()

    max_nc     = min(X_tr.shape[1] // 5, X_tr.shape[0] - 1, 25)
    candidates = list(range(2, max(max_nc, 3)))
    cv_folds   = min(cv, max(2, X_tr.shape[0] // max(candidates[0], 1)))

    results = Parallel(n_jobs=N_JOBS_CV)(
        delayed(_cv_score_for_nc)(nc, X_tr, y_s, cv_folds)
        for nc in candidates
    )
    results.sort(key=lambda x: x[0])

    best_nc, best_mse = results[0]
    no_improve = 0
    for nc, mse in results:
        if mse < best_mse:
            best_mse, best_nc = mse, nc
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    best_nc  = max(2, int(best_nc * 0.8))
    pls_fit  = PLSRegression(n_components=best_nc, scale=False, max_iter=500, tol=1e-6)
    pls_fit.fit(X_tr, y_s.reshape(-1, 1))
    print(f"      [{param_name}] nc={best_nc}  CV MSE={best_mse:.6f}")
    return pls_fit, best_nc, best_mse, y_sc

def train_per_param_models(X_tr, y_tr, pnames):

    models = []
    print(f"    Training {len(pnames)} per-parameter PLS models (GridSearchCV)…")

    for i, pname in enumerate(pnames):

        y_col = y_tr[:, i]

        # Scale target
        y_scaler = StandardScaler()
        y_scaled = y_scaler.fit_transform(y_col.reshape(-1, 1)).ravel()

        max_comp = min(X_tr.shape[1], 20)

        param_grid = {
            'n_components': list(range(1, max_comp))
        }

        pls = PLSRegression(scale=True)

        grid = GridSearchCV(
            pls,
            param_grid,
            cv=10,
            scoring='neg_mean_squared_error',
            n_jobs=-1
        )

        grid.fit(X_tr, y_scaled)

        best_pls = grid.best_estimator_

        # 🔹 Proper CV MSE (positive value)
        best_mse = -grid.best_score_

        print(f"      [{pname}] best n_components = {grid.best_params_['n_components']}  CV MSE = {best_mse:.6f}")

        models.append({
            'pls': best_pls,
            'y_sc': y_scaler,
            'param': pname,
            'nc': grid.best_params_['n_components'],
            'mse': best_mse      # ← THIS WAS MISSING
        })

    return models

# ============================================================================
# AGGREGATED PREDICTION
# Strategies: 'concat'  → stack K predictions (default, equivalent to multi-output)
#              'weighted' → R²-weighted average across models for the same column
#                           (useful when multiple models share the same param group)
# ============================================================================
def predict_per_param(models, Xs_chunk):
    """
    Given a preprocessed chunk (N × features), run each model and collect
    predictions into a (N × K) array.
    """
    cols = []
    for m in models:
        T   = Xs_chunk @ m['pls'].x_rotations_     # (N, nc)
        raw = T @ m['pls'].y_loadings_.T + m['pls']._y_mean   # (N, 1)
        col = m['y_sc'].inverse_transform(raw)      # (N, 1) unscaled
        cols.append(col)
    return np.hstack(cols)   # (N, K)

# ============================================================================
# METRICS
# ============================================================================
def calculate_metrics(y_true, y_pred, param_names):
    y_true = sanitize_array(y_true); y_pred = sanitize_array(y_pred)
    return pd.DataFrame([{'Parameter': p,
                          'MSE': mean_squared_error(y_true[:, i], y_pred[:, i]),
                          'R2':  r2_score(y_true[:, i], y_pred[:, i]),
                          'MAE': mean_absolute_error(y_true[:, i], y_pred[:, i])}
                         for i, p in enumerate(param_names)])

def perform_paired_ttest(y_true, y_pred, param_names, pid):
    y_true = sanitize_array(y_true); y_pred = sanitize_array(y_pred)
    rows = []
    for i, pname in enumerate(param_names):
        rv, pv = y_true[:, i], y_pred[:, i]
        mask   = ~np.isnan(rv) & ~np.isnan(pv); rv, pv = rv[mask], pv[mask]
        t, p   = ttest_rel(rv, pv) if len(rv) > 1 else (np.nan, np.nan)
        rows.append({'Participant': f'P{pid}', 'Parameter': pname,
                     'T_statistic': t, 'P_value': p,
                     'Significance (α=0.05)': 'Significant'
                     if not np.isnan(p) and p < 0.05 else 'Not Significant'})
    return pd.DataFrame(rows)

# ============================================================================
# PLOTTING
# ============================================================================
def plot_average_trajectory_per_parameter(y_true, y_pred, param_name, output_dir, participant_id):
    y_true = sanitize_array(y_true); y_pred = sanitize_array(y_pred)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(np.arange(len(y_true)), y_true, label='Real Movement Parameter Value',      alpha=0.7, lw=1.5, color='blue')
    ax.plot(np.arange(len(y_pred)), y_pred, label='Predicted Movement Parameter Value', alpha=0.7, lw=1.5,
            linestyle='--', color='orange')
    ax.axhline(np.mean(y_true), color='blue',   linestyle=':', lw=1.5,
               label=f'Avg Real: {np.mean(y_true):.3f}')
    ax.axhline(np.mean(y_pred), color='orange', linestyle=':', lw=1.5,
               label=f'Avg Pred: {np.mean(y_pred):.3f}')
    ax.set_xlabel('Time (samples)'); ax.set_ylabel(param_name)
    ax.set_title(f'P{participant_id}: Real vs Predicted — {param_name}', fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(output_dir / f'P{participant_id}_{param_name.replace("/","_")}_trajectory.png', dpi=150)
    plt.close()

def plot_scatter_per_parameter(y_true, y_pred, param_name, output_dir, participant_id):
    yt = np.asarray(y_true, np.float64); yp = np.asarray(y_pred, np.float64)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if mask.sum() == 0: return
    yt = np.clip(yt[mask], -1e6, 1e6); yp = np.clip(yp[mask], -1e6, 1e6)
    r2 = r2_score(yt, yp) if not (np.all(yt == yt[0]) or np.all(yp == yp[0])) else np.nan
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(yt, yp, alpha=0.5, s=30, color='steelblue')
    mn, mx = min(yt.min(), yp.min()), max(yt.max(), yp.max())
    ax.plot([mn, mx], [mn, mx], 'r--', lw=2, label='Perfect Prediction')
    ax.text(0.05, 0.95, f'R²={r2:.3f}' if not np.isnan(r2) else 'R²=N/A',
            transform=ax.transAxes, va='top', fontsize=12, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
    ax.set_xlabel('Real'); ax.set_ylabel('Predicted')
    ax.set_title(f'P{participant_id}: {param_name}', fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(output_dir / f'P{participant_id}_{param_name.replace("/","_")}_scatter.png', dpi=150)
    plt.close()

def plot_windowed_trajectory(y_true, y_pred, param_name, output_dir, participant_id,
                              sfreq=500.0, window_sec=150.0):
    ws = int(window_sec * sfreq); n = min(len(y_true), len(y_pred)); nw = n // ws
    if nw < 2: return
    yt = sanitize_array(y_true[:nw * ws]).reshape(nw, ws)
    yp = sanitize_array(y_pred[:nw * ws]).reshape(nw, ws)
    t_mean, t_std = yt.mean(1), yt.std(1); p_mean, p_std = yp.mean(1), yp.std(1)
    x_ax = np.arange(nw) * window_sec
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(x_ax, t_mean, 'b-o', label='Real (15 s avg)', lw=2, markersize=5)
    ax.fill_between(x_ax, t_mean - t_std, t_mean + t_std, alpha=0.18, color='blue')
    ax.plot(x_ax, p_mean, color='orange', linestyle='--', marker='s',
            label='Predicted (15 s avg)', lw=2, markersize=5)
    ax.fill_between(x_ax, p_mean - p_std, p_mean + p_std, alpha=0.18, color='orange')
    ax.set_xlabel('Time (seconds)'); ax.set_ylabel(f'{param_name} (mean±std)')
    ax.set_title(f'P{participant_id}: 15 s-Windowed Avg — {param_name}', fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(output_dir / f'P{participant_id}_{param_name.replace("/","_")}_windowed15s.png', dpi=150)
    plt.close()

def plot_param_model_comparison(model_configs, output_dir, prefix):
    """Bar chart comparing per-parameter n_components and CV MSE."""
    params = [m['param'] for m in model_configs]
    ncs    = [m['nc']    for m in model_configs]
    mses = [m.get('mse', np.nan) for m in model_configs]
    x      = np.arange(len(params))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(max(10, len(params)*1.5), 5))
    ax1.bar(x, ncs, color='steelblue', alpha=0.8)
    ax1.set_xticks(x); ax1.set_xticklabels(params, rotation=30, ha='right')
    ax1.set_ylabel('n_components'); ax1.set_title('PLS n_components per Parameter')
    ax1.grid(True, axis='y', alpha=0.3)
    ax2.bar(x, mses, color='orange', alpha=0.8)
    ax2.set_xticks(x); ax2.set_xticklabels(params, rotation=30, ha='right')
    ax2.set_ylabel('CV MSE'); ax2.set_title('CV MSE per Parameter')
    ax2.grid(True, axis='y', alpha=0.3)
    plt.suptitle(f'{prefix}: Per-Parameter PLS Configuration', fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / f'{prefix}_model_configs.png', dpi=150)
    plt.close()

# ============================================================================
# PER-PARAM EVALUATION  (pseudo-online, aggregated inference)
# ============================================================================
def _evaluate_per_param(models, x_pipeline, X_te, y_te, pnames,
                        sfreq_val, pid, prefix, output_dir):
    chunk_size = 100
    n_out      = len(models)
    n_samples  = X_te.shape[0]
    y_pred_buf = np.empty((n_samples, n_out), dtype=np.float64)

    whitener, pca_pls, x_sc = x_pipeline
    po = PseudoOnlineBatchIterator(X_te, chunk_size=chunk_size, participant_id=pid)
    t0 = time.time()

    for batch_idx, chunk in po:
        # preprocessing
        Xw  = whitener.transform(chunk)
        Xp  = pca_pls.transform(Xw)
        Xs  = x_sc.transform(Xp)

        # ← AGGREGATE: one prediction per model, stacked horizontally
        raw = predict_per_param(models, Xs)   # (batch, n_out)

        start = batch_idx * chunk_size
        end   = min(start + chunk.shape[0], n_samples)
        y_pred_buf[start:end] = raw[:end - start]

    print(f"  Prediction: {po.n_batches} chunks in {time.time()-t0:.2f}s")

    y_pred = sanitize_array(y_pred_buf[:n_samples])
    y_true = sanitize_array(y_te[:y_pred.shape[0]])
    n_min  = min(y_pred.shape[0], y_true.shape[0])
    y_pred, y_true = y_pred[:n_min], y_true[:n_min]

    lat     = np.array(po.latencies)
    mean_ms = lat.mean() * 1000
    rtf     = lat.mean() / (chunk_size / sfreq_val)
    print(f"  Latency: mean={mean_ms:.2f} ms  RTF={rtf:.4f}")

    m_df                = calculate_metrics(y_true, y_pred, pnames)
    m_df['Participant'] = f'P{pid}'
    m_df                = m_df[['Participant', 'Parameter', 'MSE', 'R2', 'MAE']]
    for i, pname in enumerate(pnames):
        plot_average_trajectory_per_parameter(y_true[:, i], y_pred[:, i], pname, output_dir, f'{prefix}_{pid}')
        plot_scatter_per_parameter(y_true[:, i], y_pred[:, i], pname, output_dir, f'{prefix}_{pid}')
        plot_windowed_trajectory(y_true[:, i], y_pred[:, i], pname, output_dir, f'{prefix}_{pid}', sfreq=sfreq_val)

    # model configuration plot
    plot_param_model_comparison(models, output_dir, f'{prefix}_{pid}')

    t_df  = perform_paired_ttest(y_true, y_pred, pnames, pid)
    l_df  = pd.DataFrame({'Participant': f'P{pid}', 'Chunk': np.arange(len(lat)), 'Latency_ms': lat * 1000})
    ls_df = pd.DataFrame({'Participant': [f'P{pid}'], 'Mean_ms': [mean_ms], 'Std_ms': [lat.std() * 1000],
                          'Min_ms': [lat.min() * 1000], 'Max_ms': [lat.max() * 1000], 'RTF': [rtf]})
    return m_df, t_df, l_df, ls_df, models

# ============================================================================
# PREPROCESSING WORKER
# ============================================================================
def _preprocess_one(mat_file, selected_channels):
    pid = extract_participant_id(mat_file)
    if pid is None: return None
    kin_data, eeg_data, sfreq, kin_names, eeg_names, kin_sfreq = load_kin_eeg_data(mat_file)
    if kin_data is None: return None
    raw_pca, _, _ = load_and_preprocess_data(eeg_data, eeg_names, sfreq, selected_channels)
    eeg_clean     = raw_pca.get_data()
    weighted_erds = extract_weighted_erds(eeg_clean, sfreq, [(4, 8), (9, 11)], [3.25, 3.45])
    all_erds      = weighted_erds[..., np.newaxis]
    primary_data, primary_names = extract_primary_kinetic_parameters(kin_data, kin_names)
    print(f"  ✓ P{pid}: {primary_data.shape[1]} params [{', '.join(primary_names)}]")
    return mat_file, dict(participant_id=pid, sfreq=sfreq, kin_sfreq=kin_sfreq,
                           all_erds_features=all_erds,
                           primary_data=primary_data, primary_names=primary_names)

# ============================================================================
# MAIN PIPELINE
# ============================================================================
def run_pipeline(folder_path, selected_channels, output_dir, n_jobs_preproc=1):
    """
    Per-parameter PLS decoder.
    Trains K separate PLSRegressors (one per Movement Parameter parameter) and aggregates
    their predictions pseudo-online.
    """
    folder     = Path(folder_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    file_list  = sorted(folder.glob('*.mat'))
    if not file_list:
        print(f"No .mat files in {folder_path}"); return
    print(f"Found {len(file_list)} .mat file(s)")

    # ── PHASE 0: PREPROCESS ──────────────────────────────────────────────────
    print(f"\n{'='*80}\nPHASE 0: PREPROCESSING\n{'='*80}")
    results = Parallel(n_jobs=n_jobs_preproc, backend='loky')(
        delayed(_preprocess_one)(mf, selected_channels)
        for mf in tqdm(file_list, desc='Preprocessing')
    )
    preprocessed = {mf: pp for r in results if r is not None for mf, pp in [r]}
    if not preprocessed: print("Nothing preprocessed. Exiting."); return

    pid_to_files = defaultdict(list)
    for mf, pp in preprocessed.items():
        pid_to_files[pp['participant_id']].append(mf)

    def _build_XY(pp):
        e = pp['all_erds_features']; y = pp['primary_data']
        n = min(e.shape[1], y.shape[0])
        return e[:, :n, :].transpose(1, 0, 2).reshape(n, -1), y[:n, :]

    ss_metrics, ss_ttests, ss_lat, ss_lat_sum = [], [], [], []
    si_metrics, si_ttests, si_lat, si_lat_sum = [], [], [], []
    ss_model_configs_all = []
    si_model_configs_all = []

    # ── PHASE 1: SUBJECT-SPECIFIC ────────────────────────────────────────────
    print(f"\n{'='*80}\nPHASE 1: SUBJECT-SPECIFIC (Per-Parameter PLS)\n{'='*80}")
    for pid in sorted(pid_to_files):
        X_list, y_list = [], []; sfreq_pid = None
        for mf in pid_to_files[pid]:
            X, y = _build_XY(preprocessed[mf]); X_list.append(X); y_list.append(y)
            if sfreq_pid is None: sfreq_pid = preprocessed[mf]['sfreq']
        X_all  = np.concatenate(X_list); y_all = np.concatenate(y_list)
        pnames = preprocessed[pid_to_files[pid][0]]['primary_names']

        X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=0.2, random_state=42)
        print(f"\n  P{pid}: Train={X_tr.shape[0]}  Test={X_te.shape[0]}")

        X_tr_s, X_te_s, whitener, pca_pls, x_sc = prepare_pls_features(X_tr, X_te, n_pca_whiten=10)

        # ← KEY: train one model per parameter
        models = train_per_param_models(X_tr_s, y_tr, pnames)

        m, t, l, ls, fitted_models = _evaluate_per_param(
            models, (whitener, pca_pls, x_sc),
            X_te, y_te, pnames, sfreq_pid, pid, 'SS', output_dir)

        for fm in fitted_models:
            ss_model_configs_all.append({'Participant': f'P{pid}', 'Parameter': fm['param'],
                                         'n_components': fm['nc'], 'CV_MSE': fm['mse']})
        ss_metrics.append(m); ss_ttests.append(t); ss_lat.append(l); ss_lat_sum.append(ls)
        print(m.to_string(index=False))

    # ── PHASE 2: SUBJECT-INDEPENDENT ─────────────────────────────────────────
    print(f"\n{'='*80}\nPHASE 2: SUBJECT-INDEPENDENT (Per-Parameter PLS)\n{'='*80}")
    part_splits = {}; X_gtr, y_gtr = [], []; g_pnames = g_sfreq = None
    for pid in sorted(pid_to_files):
        X_list, y_list = [], []; sfreq_pid = None
        for mf in pid_to_files[pid]:
            X, y = _build_XY(preprocessed[mf]); X_list.append(X); y_list.append(y)
            if sfreq_pid is None: sfreq_pid = preprocessed[mf]['sfreq']
        X_all  = np.concatenate(X_list); y_all = np.concatenate(y_list)
        pnames = preprocessed[pid_to_files[pid][0]]['primary_names']
        X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=0.2, random_state=42)
        part_splits[pid] = (X_te, y_te, pnames, sfreq_pid)
        X_gtr.append(X_tr); y_gtr.append(y_tr)
        if g_pnames is None: g_pnames = pnames; g_sfreq = sfreq_pid

    if X_gtr:
        X_gtr = np.concatenate(X_gtr); y_gtr = np.concatenate(y_gtr)
        Xgtr_s, _, whitener, pca_pls, g_x_sc = prepare_pls_features(X_gtr, X_gtr, n_pca_whiten=10)
        print(f"  Global pool: {X_gtr.shape[0]} samples — training {len(g_pnames)} SI models…")
        si_models = train_per_param_models(Xgtr_s, y_gtr, g_pnames)

        for fm in si_models:
            si_model_configs_all.append({'Parameter': fm['param'],
                                         'n_components': fm['nc'], 'CV_MSE': fm['mse']})
        plot_param_model_comparison(si_models, output_dir, 'SI_global')

        for pid in sorted(part_splits):
            X_te, y_te, pnames, sfreq_pid = part_splits[pid]
            print(f"\n  Evaluating SI on P{pid} ({X_te.shape[0]} samples)…")
            m, t, l, ls, _ = _evaluate_per_param(
                si_models, (whitener, pca_pls, g_x_sc),
                X_te, y_te, pnames, sfreq_pid, pid, 'SI', output_dir)
            si_metrics.append(m); si_ttests.append(t); si_lat.append(l); si_lat_sum.append(ls)

    # ── PHASE 3: EXCEL ───────────────────────────────────────────────────────
    print(f"\n{'='*80}\nPHASE 3: WRITING EXCEL\n{'='*80}")
    excel_path = output_dir / 'pls_per_param_results.xlsx'
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        if ss_model_configs_all:
            pd.DataFrame(ss_model_configs_all).to_excel(writer, sheet_name='SS_PLS_Config', index=False)
        if si_model_configs_all:
            pd.DataFrame(si_model_configs_all).to_excel(writer, sheet_name='SI_PLS_Config', index=False)
        for tag, metrics, ttests, lat, lat_sum in [
                ('SS', ss_metrics, ss_ttests, ss_lat, ss_lat_sum),
                ('SI', si_metrics, si_ttests, si_lat, si_lat_sum)]:
            if not metrics: continue
            all_m = pd.concat(metrics, ignore_index=True)
            all_m.to_excel(writer, sheet_name=f'{tag}_All_Metrics', index=False)
            all_m.groupby('Parameter')[['MSE', 'R2', 'MAE']].mean().reset_index() \
                 .to_excel(writer, sheet_name=f'{tag}_Avg_By_Parameter', index=False)
            pd.DataFrame({'Metric': ['MSE', 'R2', 'MAE'],
                          'Mean':   [all_m[m].mean() for m in ['MSE', 'R2', 'MAE']],
                          'Std':    [all_m[m].std()  for m in ['MSE', 'R2', 'MAE']],
                          'Min':    [all_m[m].min()  for m in ['MSE', 'R2', 'MAE']],
                          'Max':    [all_m[m].max()  for m in ['MSE', 'R2', 'MAE']]}) \
              .to_excel(writer, sheet_name=f'{tag}_Overall_Summary', index=False)
            if ttests: pd.concat(ttests, ignore_index=True).to_excel(writer, sheet_name=f'{tag}_TTest', index=False)
            if lat:    pd.concat(lat,    ignore_index=True).to_excel(writer, sheet_name=f'{tag}_Latency', index=False)
            if lat_sum: pd.concat(lat_sum, ignore_index=True).to_excel(writer, sheet_name=f'{tag}_LatSummary', index=False)
    print(f"Saved → {excel_path}")

# ============================================================================
# ENTRY POINT
# ============================================================================
if __name__ == "__main__":
    folder_path       = "..\cmt\data"
    selected_channels = ['C3', 'CP1', 'CP2', 'Cz', 'FC2', 'FC6', 'Fp1', 'P3', 'C4']
    output_dir        = "..\cmt\output_directory"
    run_pipeline(folder_path, selected_channels, output_dir)
