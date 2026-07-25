import scipy.io
import numpy as np
import mne
from pathlib import Path
import os
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import re
from mne.preprocessing import ICA
from mne_icalabel import label_components
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import warnings
import time
import random
from tqdm import tqdm
from collections import defaultdict
warnings.filterwarnings('ignore')
from tqdm.auto import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torch.cuda.amp as amp
from scipy.stats import ttest_rel

# ============================================================================
# GPU SETUP
# ============================================================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
n_gpus = torch.cuda.device_count()
print(f"Using device: {device}")
if torch.cuda.is_available():
    for i in range(n_gpus):
        props  = torch.cuda.get_device_properties(i)
        mem_gb = props.total_memory / 1024**3
        print(f"  GPU {i}: {props.name}  ({mem_gb:.1f} GB)")
    torch.backends.cudnn.benchmark        = True
    torch.backends.cudnn.deterministic    = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True
else:
    print("  No CUDA GPU found — running on CPU")

_NUM_WORKERS = min(8, max(2, os.cpu_count() // 2))
_PIN_MEMORY  = torch.cuda.is_available()

# ============================================================================
# HYPERPARAMETER SEARCH SPACE
# ============================================================================
MLP_HPARAM_GRID = [
    # {'hidden': [64, 32, 16],         'dropout': [0.30, 0.30, 0.30],       'lr': 1e-3, 'batch': 1024},
    # {'hidden': [128, 64, 32],        'dropout': [0.30, 0.30, 0.30],        'lr': 1e-3, 'batch': 1024},
    # {'hidden': [256, 128, 64],       'dropout': [0.30, 0.30, 0.30],        'lr': 1e-3, 'batch': 1024},
    # {'hidden': [512, 256, 128],       'dropout': [0.30, 0.30, 0.30],        'lr': 1e-3, 'batch': 1024},
    {'hidden': [1024, 512, 256],       'dropout': [0.30, 0.30, 0.30],        'lr': 1e-3, 'batch': 1024}
]

DEFAULT_ERDS_BANDS = [
    (0.5, 4,  1.0, 'delta'),
    (4,   8,  2.5, 'theta'),
    (8,  12,  3.0, 'mu'),
    (13, 30,  1.0, 'beta'),
]

# ============================================================================
# PSEUDO-ONLINE BATCH ITERATOR
# ============================================================================
class PseudoOnlineBatchIterator:
    def __init__(self, data, chunk_size=50, participant_id=None):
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
        for batch_start in pbar:
            chunk   = self.data[batch_start: batch_start + self.chunk_size]
            t0      = time.perf_counter()
            yield batch_start // self.chunk_size, chunk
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
def flatten_nested_list(nested_list):
    flat = []
    for item in nested_list:
        if isinstance(item, (list, np.ndarray)):
            flat.extend(flatten_nested_list(item))
        else:
            flat.append(item)
    return flat

def clean_name(name):
    return name.strip().replace('\u200b', '').replace('\u00a0', '').upper()

def sanitize_array(arr, clip=1e6):
    arr = np.asarray(arr, dtype=np.float64)
    return np.clip(np.nan_to_num(arr, nan=0., posinf=clip, neginf=-clip), -clip, clip)

# ============================================================================
# ★ NEW: MinMax scaler helper for input features X
# ============================================================================
def fit_x_scaler(X_tr):
    """
    Fit a MinMaxScaler on training features.
    Returns the fitted scaler.
    """
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(X_tr)
    return scaler

# ============================================================================
# DATA LOADING
# ============================================================================
def load_kin_eeg_data(mat_file):
    mat  = scipy.io.loadmat(mat_file)
    if 'hs' not in mat:
        return [None]*6
    hs   = mat['hs'][0, 0]
    if 'kin' not in hs.dtype.names or 'eeg' not in hs.dtype.names:
        return [None]*6
    kin  = hs['kin'][0, 0]
    if 'sig' not in kin.dtype.names or 'names' not in kin.dtype.names:
        return [None]*6
    kin_data  = kin['sig']
    kin_names = [str(n).strip() for n in flatten_nested_list(kin['names'])]
    kin_sfreq = float(kin['samplingrate'][0, 0]) if 'samplingrate' in kin.dtype.names else 500
    eeg  = hs['eeg'][0, 0]
    if 'sig' not in eeg.dtype.names or 'names' not in eeg.dtype.names:
        return [None]*6
    eeg_data  = eeg['sig']
    eeg_names = [str(n).strip() for n in flatten_nested_list(eeg['names'])]
    return kin_data, eeg_data, 500, kin_names, eeg_names, kin_sfreq

def extract_participant_id(mat_file):
    m = re.search(r'P(\d+)', Path(mat_file).stem)
    return int(m.group(1)) if m else None

def remove_artifact(raw, n_components=9):
    ica      = ICA(n_components=n_components, random_state=97, max_iter=800)
    raw_filt = raw.copy().filter(l_freq=1.0, h_freq=None)
    ica.fit(raw_filt)
    iclabels = label_components(raw_filt, ica, 'iclabel')
    bad      = [i for i, lbl in enumerate(iclabels['labels'])
                if lbl in ['eye', 'muscle', 'heart', 'line_noise']]
    ica.exclude = bad
    return ica.apply(raw.copy())

def load_and_preprocess_data(eeg_data, eeg_names, sfreq, selected_channels=None, n_pca=9):
    if not selected_channels:
        selected_channels = eeg_names
    cleaned_all = [clean_name(c) for c in eeg_names]
    cleaned_sel = [clean_name(c) for c in selected_channels]
    sel_idx     = [i for i, c in enumerate(cleaned_all) if c in cleaned_sel]
    sel_eeg     = eeg_data[:, sel_idx]
    scaler      = MinMaxScaler(feature_range=(0, 1))
    sel_eeg     = scaler.fit_transform(sel_eeg)
    info  = mne.create_info(ch_names=[eeg_names[i] for i in sel_idx], sfreq=sfreq, ch_types='eeg')
    raw   = mne.io.RawArray(sel_eeg.T, info)
    raw.set_montage(mne.channels.make_standard_montage('standard_1020'), on_missing='ignore')
    raw_clean = remove_artifact(raw)
    pca       = PCA(n_components=n_pca)
    eeg_pc    = pca.fit_transform(sel_eeg)
    raw_pca   = mne.io.RawArray(eeg_pc.T,
                 mne.create_info([f'PC{i+1}' for i in range(n_pca)], sfreq, 'eeg'))
    return raw_pca, scaler, pca

# ============================================================================
# ERDS EXTRACTION
# ============================================================================
def extract_erds(eeg_data, sfreq, baseline_period=(0, 0.1), band=None):
    from scipy.signal import hilbert

    if band is None:
        band = DEFAULT_ERDS_BANDS                         

    low, high   = band                          
    bl          = int(baseline_period[1] * sfreq)

    f           = mne.filter.filter_data(eeg_data, sfreq, low, high, verbose=False)
    power       = np.abs(hilbert(f, axis=1)) ** 2
    b           = np.mean(power[:, :bl], axis=1, keepdims=True)
    b           = np.where(b < 1e-30, 1e-30, b)

    return (power - b) / b                      


def extract_weighted_erds(eeg_data, sfreq, bands, weights=None, baseline_period=(0, 0.1)):
    if weights is None:
        weights = np.ones(len(bands)) / len(bands)
    weights  = np.array(weights) / np.sum(weights)
    weighted = None
    for band, w in zip(bands, weights):
        erds = extract_erds(eeg_data, sfreq, baseline_period=baseline_period, band=band)
        weighted = w * erds if weighted is None else weighted + w * erds
    return weighted

# ============================================================================
# PRIMARY Movement Parameter PARAMETER EXTRACTION
# ============================================================================
def extract_primary_kinetic_parameters(kin_data, kin_names):
    kin_upper = [n.upper() for n in kin_names]
    force_idx, pos_idx, ang_idx = [], [], []
    force_ch,  pos_ch,  ang_ch  = [], [], []
    for i, name in enumerate(kin_upper):
        if 'FORCE' in name or 'F_' in name or (name.startswith('F') and len(name) <= 3):
            force_idx.append(i); force_ch.append(kin_names[i])
        elif 'POSITION' in name or 'POS' in name or any(x in name for x in ['X_','Y_','Z_']):
            pos_idx.append(i);   pos_ch.append(kin_names[i])
        elif 'ANGLE' in name or 'THETA' in name or 'ROT' in name:
            ang_idx.append(i);   ang_ch.append(kin_names[i])
    parts, names = [], []
    n_force = n_pos = n_angle = 0
    if force_idx:
        parts.append(kin_data[:, force_idx]); names.extend(force_ch); n_force = len(force_idx)
    if pos_idx:
        parts.append(kin_data[:, pos_idx]);   names.extend(pos_ch);   n_pos   = len(pos_idx)
    if ang_idx:
        parts.append(kin_data[:, ang_idx]);   names.extend(ang_ch);   n_angle = len(ang_idx)
    else:
        n_samp = parts[0].shape[0] if parts else kin_data.shape[0]
        parts.append(np.zeros((n_samp, 1))); names.append('AngleEstimate'); n_angle = 1
    primary_data = np.concatenate(parts, axis=1) if parts else np.zeros((kin_data.shape[0], 0))
    param_info   = {
        'force':    {'start': 0,        'end': n_force,               'channels': force_ch or []},
        'position': {'start': n_force,  'end': n_force+n_pos,         'channels': pos_ch or []},
        'angle':    {'start': n_force+n_pos, 'end': n_force+n_pos+n_angle,
                     'channels': ang_ch if ang_idx else ['AngleEstimate']},
    }
    return primary_data, names, param_info

# ============================================================================
# MLP MODEL
# ============================================================================
class ConfigurableMLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_sizes, dropouts):
        super().__init__()
        layers  = []
        in_dim  = input_dim
        for h, d in zip(hidden_sizes, dropouts):
            layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(d)]
            in_dim   = h
        layers.append(nn.Linear(in_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return torch.clamp(self.net(x), -1e4, 1e4)

def _make_loader(X, y, batch_size, shuffle):
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                       torch.tensor(y, dtype=torch.float32))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      pin_memory=_PIN_MEMORY, num_workers=_NUM_WORKERS,
                      persistent_workers=(_NUM_WORKERS > 0),
                      prefetch_factor=2 if _NUM_WORKERS > 0 else None)

def _train_single_config(X_tr, y_tr, X_va, y_va, input_dim, output_dim,
                          hp, num_epochs=200, patience=12):
    model      = ConfigurableMLP(input_dim, output_dim, hp['hidden'], hp['dropout']).to(device)
    if n_gpus > 1:
        model  = nn.DataParallel(model)
    optimizer  = optim.Adam(model.parameters(), lr=hp['lr'])
    scheduler  = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    criterion  = nn.MSELoss()
    scaler_amp = amp.GradScaler(enabled=_PIN_MEMORY)
    tr_loader  = _make_loader(X_tr, y_tr, hp['batch'], True)
    va_loader  = _make_loader(X_va, y_va, hp['batch'], False)

    best_val   = float('inf')
    best_state = None
    patience_c = 0

    epoch_bar = tqdm(range(num_epochs), desc="Training", unit="epoch", colour="blue")

    for epoch in epoch_bar:
        model.train()
        for xb, yb in tr_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with amp.autocast(enabled=_PIN_MEMORY):
                loss = criterion(model(xb), yb)
            scaler_amp.scale(loss).backward()
            scaler_amp.step(optimizer); scaler_amp.update()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in va_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                with amp.autocast(enabled=_PIN_MEMORY):
                    val_loss += criterion(model(xb), yb).item()
        val_loss /= len(va_loader)
        scheduler.step(val_loss)

        if val_loss < best_val:
            best_val   = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_c = 0
        else:
            patience_c += 1
            if patience_c >= patience:
                break

    if best_state:
        model.load_state_dict(best_state)
    return model, best_val


def tune_and_train(X_tr, y_tr, X_va, y_va, input_dim, output_dim,
                   grid=None, num_epochs=200, patience=12):
    """Grid search over MLP_HPARAM_GRID; returns best model."""
    if grid is None:
        grid = MLP_HPARAM_GRID

    best_model = None
    best_val   = float('inf')
    best_hp    = None

    print(f"\n  Hyperparameter search over {len(grid)} configs …")
    for idx, hp in enumerate(grid):
        print(f"    Config {idx+1}/{len(grid)}: hidden={hp['hidden']} "
              f"dropout={hp['dropout']} lr={hp['lr']} batch={hp['batch']}")
        model, val = _train_single_config(X_tr, y_tr, X_va, y_va,
                                          input_dim, output_dim,
                                          hp, num_epochs, patience)
        print(f"      → val_loss={val:.6f}")
        if val < best_val:
            best_val   = val
            best_model = model
            best_hp    = hp

    print(f"\n  ✓ Best config: hidden={best_hp['hidden']} "
          f"dropout={best_hp['dropout']} lr={best_hp['lr']}  val_loss={best_val:.6f}")
    return best_model


def predict_primary(model, X_chunk):
    model.eval()
    X_t = torch.tensor(X_chunk, dtype=torch.float32).to(device, non_blocking=True)
    with torch.no_grad(), amp.autocast(enabled=_PIN_MEMORY):
        out = model(X_t)
    return out.cpu().numpy()

# ============================================================================
# METRICS
# ============================================================================
def calculate_metrics(y_true, y_pred, param_names):
    y_true = sanitize_array(y_true)
    y_pred = sanitize_array(y_pred)
    rows   = []
    for i, pname in enumerate(param_names):
        rows.append({'Parameter': pname,
                     'MSE': mean_squared_error(y_true[:, i], y_pred[:, i]),
                     'R2':  r2_score(y_true[:, i], y_pred[:, i]),
                     'MAE': mean_absolute_error(y_true[:, i], y_pred[:, i])})
    return pd.DataFrame(rows)

def perform_paired_ttest(y_true, y_pred, param_names, participant_id):
    y_true = sanitize_array(y_true); y_pred = sanitize_array(y_pred)
    rows   = []
    for i, pname in enumerate(param_names):
        rv, pv = y_true[:, i], y_pred[:, i]
        mask   = ~np.isnan(rv) & ~np.isnan(pv)
        rv, pv = rv[mask], pv[mask]
        t_stat, p_val = ttest_rel(rv, pv) if len(rv) > 1 else (np.nan, np.nan)
        rows.append({'Participant': f'P{participant_id}', 'Parameter': pname,
                     'T_statistic': t_stat, 'P_value': p_val,
                     'Significance (α=0.05)': 'Significant'
                     if (not np.isnan(p_val) and p_val < 0.05) else 'Not Significant'})
    return pd.DataFrame(rows)

# ============================================================================
# PLOTTING
# ============================================================================
def plot_average_trajectory_per_parameter(y_true, y_pred, param_name, output_dir, participant_id):
    y_true = sanitize_array(y_true); y_pred = sanitize_array(y_pred)
    fig, ax = plt.subplots(figsize=(12, 6))
    t = np.arange(len(y_true))
    ax.plot(t, y_true, label='Real Movement Parameter Values',      alpha=0.7, linewidth=1.5, color='blue')
    ax.plot(t, y_pred, label='Predicted Movement Parameter Values', alpha=0.7, linewidth=1.5, linestyle='--', color='orange')
    ax.axhline(np.mean(y_true), color='blue',   linestyle=':', linewidth=1.5,
               label=f'Avg Real: {np.mean(y_true):.3f}')
    ax.axhline(np.mean(y_pred), color='orange', linestyle=':', linewidth=1.5,
               label=f'Avg Pred: {np.mean(y_pred):.3f}')
    ax.set_xlabel('Time (samples)'); ax.set_ylabel(param_name)
    ax.set_title(f'P{participant_id}: Real vs Predicted — {param_name}', fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / f'P{participant_id}_{param_name.replace("/","_")}_trajectory.png', dpi=150)
    plt.close()

def plot_scatter_per_parameter(y_true, y_pred, param_name, output_dir, participant_id):
    y_true = np.asarray(y_true, dtype=np.float64); y_pred = np.asarray(y_pred, dtype=np.float64)
    mask   = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() == 0:
        return
    yt = np.clip(y_true[mask], -1e6, 1e6); yp = np.clip(y_pred[mask], -1e6, 1e6)
    r2 = r2_score(yt, yp) if not (np.all(yt == yt[0]) or np.all(yp == yp[0])) else np.nan
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(yt, yp, alpha=0.5, s=30, color='steelblue')
    mn, mx = min(yt.min(), yp.min()), max(yt.max(), yp.max())
    ax.plot([mn, mx], [mn, mx], 'r--', linewidth=2, label='Perfect Prediction')
    ax.text(0.05, 0.95, f'R² = {r2:.3f}' if not np.isnan(r2) else 'R² = N/A',
            transform=ax.transAxes, verticalalignment='top', fontsize=12, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
    ax.set_xlabel('Real'); ax.set_ylabel('Predicted')
    ax.set_title(f'P{participant_id}: {param_name}', fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / f'P{participant_id}_{param_name.replace("/","_")}_scatter.png', dpi=150)
    plt.close()

def plot_windowed_trajectory(y_true, y_pred, param_name, output_dir, participant_id,
                              sfreq=500.0, window_sec=150.0):
    window_samples = int(window_sec * sfreq)
    n              = min(len(y_true), len(y_pred))
    n_windows      = n // window_samples
    if n_windows < 2:
        return
    yt = sanitize_array(y_true[:n_windows * window_samples]).reshape(n_windows, window_samples)
    yp = sanitize_array(y_pred[:n_windows * window_samples]).reshape(n_windows, window_samples)
    t_mean = yt.mean(axis=1);  t_std = yt.std(axis=1)
    p_mean = yp.mean(axis=1);  p_std = yp.std(axis=1)
    x_axis = np.arange(n_windows) * window_sec
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(x_axis, t_mean, 'b-o', label='Real (window avg)', linewidth=2, markersize=5)
    ax.fill_between(x_axis, t_mean - t_std, t_mean + t_std, alpha=0.18, color='blue')
    ax.plot(x_axis, p_mean, color='orange', linestyle='--', marker='s',
            label='Predicted (window avg)', linewidth=2, markersize=5)
    ax.fill_between(x_axis, p_mean - p_std, p_mean + p_std, alpha=0.18, color='orange')
    ax.set_xlabel('Time (seconds)'); ax.set_ylabel(f'{param_name} (mean ± std)')
    ax.set_title(f'P{participant_id}: 15 s-Windowed Avg Trajectory — {param_name}',
                 fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    safe = param_name.replace('/', '_')
    plt.savefig(output_dir / f'P{participant_id}_{safe}_windowed15s.png', dpi=150)
    plt.close()

# ============================================================================
# MAIN PIPELINE
# ============================================================================
def run_pipeline(folder_path, selected_channels, output_dir):
    """
    MLP decoder — primary parameters only (Force, Position, Angle).
    ★ MinMaxScaler on X  +  StandardScaler on y.
    """
    folder     = Path(folder_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    file_list  = sorted(folder.glob('*.mat'))
    if not file_list:
        print(f"No .mat files in {folder_path}"); return
    print(f"Found {len(file_list)} .mat file(s)")

    # ── PHASE 0: PREPROCESS ─────────────────────────────────────────────────
    print(f"\n{'='*80}\nPHASE 0: PREPROCESSING\n{'='*80}")
    preprocessed = {}
    for mat_file in tqdm(file_list, desc='Preprocessing', unit='file'):
        pid = extract_participant_id(mat_file)
        if pid is None:
            continue
        kin_data, eeg_data, sfreq, kin_names, eeg_names, kin_sfreq = load_kin_eeg_data(mat_file)
        if kin_data is None:
            continue
        raw_pca, _, _ = load_and_preprocess_data(eeg_data, eeg_names, sfreq, selected_channels)
        eeg_clean     = raw_pca.get_data()

        bands   = [(4, 8), (9, 11)]
        weights = [3.25, 3.45]
        weighted_erds = extract_weighted_erds(eeg_clean, sfreq, bands, weights)
        all_erds      = weighted_erds[..., np.newaxis]

        primary_data, primary_names, param_info = extract_primary_kinetic_parameters(
            kin_data, kin_names)
        param_info['kin_sfreq'] = kin_sfreq

        preprocessed[mat_file] = dict(
            participant_id=pid, sfreq=sfreq, kin_sfreq=kin_sfreq,
            all_erds_features=all_erds,
            primary_data=primary_data,
            primary_names=primary_names,
            param_info=param_info)
        print(f"  ✓ P{pid}: {primary_data.shape[1]} primary params [{', '.join(primary_names)}]")

    if not preprocessed:
        print("Nothing preprocessed. Exiting."); return

    pid_to_files = defaultdict(list)
    for mf, pp in preprocessed.items():
        pid_to_files[pp['participant_id']].append(mf)

    def _build_XY(pp):
        erds   = pp['all_erds_features']
        y_prim = pp['primary_data']
        n      = min(erds.shape[1], y_prim.shape[0])
        X      = erds[:, :n, :].transpose(1, 0, 2).reshape(n, -1)
        y      = y_prim[:n, :]
        return X, y

    def _test_and_evaluate(model, X_test, y_test, param_names, sfreq_val, pid,
                            x_scaler, y_scaler, prefix):
        chunk_size    = 100
        preds         = []
        po            = PseudoOnlineBatchIterator(X_test, chunk_size=chunk_size, participant_id=pid)
        t0            = time.time()
        for _, chunk in po:
            # ★ MinMax-scale the chunk at inference time
            chunk_sc = x_scaler.transform(chunk)
            raw_pred = predict_primary(model, chunk_sc)
            preds.append(y_scaler.inverse_transform(raw_pred))
        print(f"  Prediction: {po.n_batches} chunks in {time.time()-t0:.2f}s")

        y_pred = sanitize_array(np.concatenate(preds, axis=0))
        y_true = sanitize_array(y_test[:y_pred.shape[0]])
        n_min  = min(y_pred.shape[0], y_true.shape[0])
        y_pred, y_true = y_pred[:n_min], y_true[:n_min]

        lat      = np.array(po.latencies)
        mean_ms  = lat.mean() * 1000
        rtf      = lat.mean() / (chunk_size / sfreq_val)
        print(f"  Latency: mean={mean_ms:.2f} ms  RTF={rtf:.4f}")

        metrics_df                = calculate_metrics(y_true, y_pred, param_names)
        metrics_df['Participant'] = f'P{pid}'
        metrics_df                = metrics_df[['Participant', 'Parameter', 'MSE', 'R2', 'MAE']]

        for i, pname in enumerate(param_names):
            plot_average_trajectory_per_parameter(y_true[:, i], y_pred[:, i], pname,
                                                   output_dir, f'{prefix}_{pid}')
            plot_scatter_per_parameter(y_true[:, i], y_pred[:, i], pname,
                                       output_dir, f'{prefix}_{pid}')
            plot_windowed_trajectory(y_true[:, i], y_pred[:, i], pname,
                                     output_dir, f'{prefix}_{pid}', sfreq=sfreq_val)

        ttest_df = perform_paired_ttest(y_true, y_pred, param_names, pid)
        lat_df   = pd.DataFrame({'Participant': f'P{pid}',
                                  'Chunk':      np.arange(len(lat)),
                                  'Latency_ms': lat * 1000})
        lat_sum  = pd.DataFrame({'Participant': [f'P{pid}'],
                                  'Mean_ms':    [mean_ms],
                                  'Std_ms':     [lat.std() * 1000],
                                  'Min_ms':     [lat.min() * 1000],
                                  'Max_ms':     [lat.max() * 1000],
                                  'RTF':        [rtf]})
        return metrics_df, ttest_df, lat_df, lat_sum

    ss_metrics, ss_ttests, ss_lat, ss_lat_sum = [], [], [], []
    si_metrics, si_ttests, si_lat, si_lat_sum = [], [], [], []

    # ── PHASE 1: SUBJECT-SPECIFIC ────────────────────────────────────────────
    print(f"\n{'='*80}\nPHASE 1: SUBJECT-SPECIFIC (MLP Primary Only)\n{'='*80}")
    for pid in sorted(pid_to_files):
        X_list, y_list = [], []
        param_info_ss  = sfreq_pid = None
        for mf in pid_to_files[pid]:
            X, y = _build_XY(preprocessed[mf])
            X_list.append(X); y_list.append(y)
            if param_info_ss is None:
                param_info_ss = preprocessed[mf]['param_info']
                sfreq_pid     = preprocessed[mf]['sfreq']
        X_all  = np.concatenate(X_list); y_all = np.concatenate(y_list)
        pnames = preprocessed[pid_to_files[pid][0]]['primary_names']

        X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=0.2, random_state=42)
        X_tr, X_va, y_tr, y_va = train_test_split(X_tr,  y_tr,  test_size=0.15, random_state=42)

        # ★ MinMaxScaler on X, StandardScaler on y
        x_sc = fit_x_scaler(X_tr)           # MinMaxScaler fitted on train X
        y_sc = StandardScaler().fit(y_tr)   # StandardScaler on y (unchanged)
        X_tr_s = x_sc.transform(X_tr); X_va_s = x_sc.transform(X_va)
        y_tr_s = y_sc.transform(y_tr);  y_va_s = y_sc.transform(y_va)

        print(f"\n  P{pid}: Train={X_tr.shape[0]} Val={X_va.shape[0]} Test={X_te.shape[0]}")
        model = tune_and_train(X_tr_s, y_tr_s, X_va_s, y_va_s, X_all.shape[1], y_all.shape[1])

        m, t, l, ls = _test_and_evaluate(model, X_te, y_te, pnames, sfreq_pid, pid,
                                          x_sc, y_sc, 'SS')
        ss_metrics.append(m); ss_ttests.append(t); ss_lat.append(l); ss_lat_sum.append(ls)
        print(m.to_string(index=False))

    # ── PHASE 2: SUBJECT-INDEPENDENT ─────────────────────────────────────────
    print(f"\n{'='*80}\nPHASE 2: SUBJECT-INDEPENDENT (MLP Primary Only)\n{'='*80}")
    participant_splits = {}
    X_gtr, y_gtr, X_gva, y_gva = [], [], [], []
    g_input = g_output = None; g_x_sc = g_y_sc = None; g_pnames = None; g_sfreq = None

    for pid in sorted(pid_to_files):
        X_list, y_list = [], []
        sfreq_pid = None
        for mf in pid_to_files[pid]:
            X, y = _build_XY(preprocessed[mf])
            X_list.append(X); y_list.append(y)
            if sfreq_pid is None:
                sfreq_pid = preprocessed[mf]['sfreq']
        X_all = np.concatenate(X_list); y_all = np.concatenate(y_list)
        pnames = preprocessed[pid_to_files[pid][0]]['primary_names']

        X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=0.2, random_state=42)
        X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.15, random_state=42)
        participant_splits[pid] = (X_te, y_te, pnames, sfreq_pid)
        X_gtr.append(X_tr); y_gtr.append(y_tr); X_gva.append(X_va); y_gva.append(y_va)
        if g_input is None:
            g_input = X_all.shape[1]; g_output = y_all.shape[1]
            g_pnames = pnames; g_sfreq = sfreq_pid

    if X_gtr:
        X_gtr = np.concatenate(X_gtr); y_gtr = np.concatenate(y_gtr)
        X_gva = np.concatenate(X_gva); y_gva = np.concatenate(y_gva)
        # ★ MinMaxScaler on global X pool, StandardScaler on global y pool
        g_x_sc = fit_x_scaler(X_gtr)
        g_y_sc = StandardScaler().fit(y_gtr)
        X_gtr_s = g_x_sc.transform(X_gtr); X_gva_s = g_x_sc.transform(X_gva)
        y_gtr_s = g_y_sc.transform(y_gtr); y_gva_s = g_y_sc.transform(y_gva)
        print(f"  Global pool: train={X_gtr.shape[0]}  val={X_gva.shape[0]}")
        si_model = tune_and_train(X_gtr_s, y_gtr_s, X_gva_s, y_gva_s, g_input, g_output)

        for pid in sorted(participant_splits):
            X_te, y_te, pnames, sfreq_pid = participant_splits[pid]
            print(f"\n  Evaluating SI on P{pid} ({X_te.shape[0]} samples)…")
            m, t, l, ls = _test_and_evaluate(si_model, X_te, y_te, pnames, sfreq_pid, pid,
                                              g_x_sc, g_y_sc, 'SI')
            si_metrics.append(m); si_ttests.append(t); si_lat.append(l); si_lat_sum.append(ls)

    # ── PHASE 3: EXCEL OUTPUT ────────────────────────────────────────────────
    print(f"\n{'='*80}\nPHASE 3: WRITING EXCEL\n{'='*80}")
    excel_path = output_dir / 'mlp_primary_only_results.xlsx'
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        for tag, metrics, ttests, lat, lat_sum in [
                ('SS', ss_metrics, ss_ttests, ss_lat, ss_lat_sum),
                ('SI', si_metrics, si_ttests, si_lat, si_lat_sum)]:
            if not metrics:
                continue
            all_m = pd.concat(metrics, ignore_index=True)
            all_m.to_excel(writer, sheet_name=f'{tag}_All_Metrics', index=False)
            all_m.groupby('Parameter')[['MSE','R2','MAE']].mean().reset_index()\
                 .to_excel(writer, sheet_name=f'{tag}_Avg_By_Parameter', index=False)
            pd.DataFrame({'Metric': ['MSE','R2','MAE'],
                          'Mean': [all_m[m].mean() for m in ['MSE','R2','MAE']],
                          'Std':  [all_m[m].std()  for m in ['MSE','R2','MAE']],
                          'Min':  [all_m[m].min()  for m in ['MSE','R2','MAE']],
                          'Max':  [all_m[m].max()  for m in ['MSE','R2','MAE']]})\
              .to_excel(writer, sheet_name=f'{tag}_Overall_Summary', index=False)
            if ttests:
                pd.concat(ttests, ignore_index=True).to_excel(writer, sheet_name=f'{tag}_TTest', index=False)
            if lat:
                pd.concat(lat, ignore_index=True).to_excel(writer, sheet_name=f'{tag}_Latency', index=False)
            if lat_sum:
                pd.concat(lat_sum, ignore_index=True).to_excel(writer, sheet_name=f'{tag}_LatSummary', index=False)
    print(f"Saved → {excel_path}")

# ============================================================================
# ENTRY POINT
# ============================================================================
if __name__ == "__main__":
    folder_path       = "..\cmt\data"
    selected_channels = ['C3', 'CP1', 'CP2', 'Cz', 'FC2', 'FC6', 'Fp1', 'P3', 'C4']
    output_dir        = "..\cmt\output_directory"
    run_pipeline(folder_path, selected_channels, output_dir)