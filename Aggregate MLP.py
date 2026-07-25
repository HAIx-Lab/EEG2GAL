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
from tqdm import tqdm
from collections import defaultdict
warnings.filterwarnings('ignore')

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
        p = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {p.name}  ({p.total_memory/1024**3:.1f} GB)")
    torch.backends.cudnn.benchmark        = True
    torch.backends.cudnn.deterministic    = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True
else:
    print("  No CUDA GPU — running on CPU")

_NUM_WORKERS = min(8, max(2, os.cpu_count() // 2))
_PIN_MEMORY  = torch.cuda.is_available()

# ============================================================================
# REFERENCE MLP CONFIG  (ported from Keras reference implementation)
# Architecture : 64 → 32 → 16  with LeakyReLU + BatchNorm + Dropout
# ============================================================================
_REF_CONFIG = {
    'hidden':  [1024, 512, 256],
    'dropout': [0.30, 0.30, 0.30],
    'lr':      1e-4,
    'batch':   1024,
}
# Every individual parameter uses the same reference architecture; grid
# search is a single entry so tune_mlp_for_param still works unchanged.
_BASE_GRID = [_REF_CONFIG]

# PARAM_GROUP_ORDER is retained only to fix a deterministic ordering when
# flattening the force/position/angle groups into individual parameters.
PARAM_GROUP_ORDER = ['force', 'position', 'angle']

DEFAULT_ERDS_BANDS = [
    (0.5, 4, 1.0, 'delta'), (4, 8, 2.5, 'theta'),
    (8, 12, 3.0, 'mu'),     (13, 30, 1.0, 'beta'),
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
def flatten_nested_list(nested_list):
    flat = []
    for item in nested_list:
        flat.extend(flatten_nested_list(item)) if isinstance(item, (list, np.ndarray)) \
            else flat.append(item)
    return flat

def clean_name(name):
    return name.strip().replace('\u200b','').replace('\u00a0','').upper()

def sanitize_array(arr, clip=1e6):
    arr = np.asarray(arr, dtype=np.float64)
    return np.clip(np.nan_to_num(arr, nan=0., posinf=clip, neginf=-clip), -clip, clip)

# ============================================================================
# ★ NEW: MinMax scaler helper for input features X
# ============================================================================
def fit_x_scaler(X_tr):
    """Fit MinMaxScaler on training features. Returns the fitted scaler."""
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(X_tr)
    return scaler

# ============================================================================
# DATA LOADING
# ============================================================================
def load_kin_eeg_data(mat_file):
    mat = scipy.io.loadmat(mat_file)
    if 'hs' not in mat: return [None]*6
    hs = mat['hs'][0, 0]
    if 'kin' not in hs.dtype.names or 'eeg' not in hs.dtype.names: return [None]*6
    kin = hs['kin'][0, 0]
    if 'sig' not in kin.dtype.names or 'names' not in kin.dtype.names: return [None]*6
    kin_data  = kin['sig']
    kin_names = [str(n).strip() for n in flatten_nested_list(kin['names'])]
    kin_sfreq = float(kin['samplingrate'][0,0]) if 'samplingrate' in kin.dtype.names else 500
    eeg = hs['eeg'][0, 0]
    if 'sig' not in eeg.dtype.names or 'names' not in eeg.dtype.names: return [None]*6
    return kin_data, eeg['sig'], 500, kin_names, \
           [str(n).strip() for n in flatten_nested_list(eeg['names'])], kin_sfreq

def extract_participant_id(mat_file):
    m = re.search(r'P(\d+)', Path(mat_file).stem)
    return int(m.group(1)) if m else None

def remove_artifact(raw, n_components=9):
    ica = ICA(n_components=n_components, random_state=97, max_iter=800)
    rf  = raw.copy().filter(l_freq=1.0, h_freq=None)
    ica.fit(rf)
    ic  = label_components(rf, ica, 'iclabel')
    ica.exclude = [i for i, l in enumerate(ic['labels'])
                   if l in ['eye','muscle','heart','line_noise']]
    return ica.apply(raw.copy())

def load_and_preprocess_data(eeg_data, eeg_names, sfreq, selected_channels=None, n_pca=9):
    if not selected_channels: selected_channels = eeg_names
    ca  = [clean_name(c) for c in eeg_names]
    cs  = [clean_name(c) for c in selected_channels]
    idx = [i for i, c in enumerate(ca) if c in cs]
    sel = MinMaxScaler(feature_range=(0,1)).fit_transform(eeg_data[:, idx])
    raw = mne.io.RawArray(sel.T,
          mne.create_info([eeg_names[i] for i in idx], sfreq, 'eeg'))
    raw.set_montage(mne.channels.make_standard_montage('standard_1020'), on_missing='ignore')
    raw_c = remove_artifact(raw)
    pca   = PCA(n_components=n_pca)
    pc    = pca.fit_transform(sel)
    return mne.io.RawArray(pc.T,
           mne.create_info([f'PC{i+1}' for i in range(n_pca)], sfreq, 'eeg')), None, pca

# ============================================================================
# ERDS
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
# EXTRACT PRIMARY PARAMETER GROUPS
# ============================================================================
def extract_parameter_groups(kin_data, kin_names):
    kin_upper = [n.upper() for n in kin_names]
    groups    = {'force': ([], []), 'position': ([], []), 'angle': ([], [])}

    for i, name in enumerate(kin_upper):
        if 'FORCE' in name or 'F_' in name or (name.startswith('F') and len(name) <= 3):
            groups['force'][0].append(i); groups['force'][1].append(kin_names[i])
        elif 'POSITION' in name or 'POS' in name or any(x in name for x in ['X_','Y_','Z_']):
            groups['position'][0].append(i); groups['position'][1].append(kin_names[i])
        elif 'ANGLE' in name or 'THETA' in name or 'ROT' in name:
            groups['angle'][0].append(i); groups['angle'][1].append(kin_names[i])

    if not groups['angle'][0]:
        dummy = np.zeros((kin_data.shape[0], 1))
        return {g: {'data': kin_data[:, idx] if idx else dummy,
                    'channels': ch if ch else ['AngleEstimate']}
                for g, (idx, ch) in groups.items()}

    return {g: {'data': kin_data[:, idx], 'channels': ch}
            for g, (idx, ch) in groups.items() if idx}

def flatten_param_groups(param_groups):
    """
    Flatten the force/position/angle groups produced by
    extract_parameter_groups() into a single list of INDIVIDUAL parameters.

    Returns:
        names     : list of individual parameter (channel) names, e.g.
                    ['Fx','Fy','Fz','Px','Py', ...]
        data      : (n_samples, n_params) array, one column per parameter,
                    ordered to match `names`
        group_of  : {param_name: group_name} lookup, kept only so results
                    can still be reported/grouped by force/position/angle
    """
    names, cols, group_of = [], [], {}
    for g in PARAM_GROUP_ORDER:
        if g not in param_groups: continue
        d, chs = param_groups[g]['data'], param_groups[g]['channels']
        for j, ch in enumerate(chs):
            names.append(ch)
            cols.append(d[:, j:j+1])
            group_of[ch] = g
    data = np.concatenate(cols, axis=1) if cols else np.zeros((next(iter(param_groups.values()))['data'].shape[0], 0))
    return names, data, group_of

# ============================================================================
# MLP MODEL  — Reference architecture (LeakyReLU + BatchNorm + Dropout)
# Matches the Keras reference:
#   Dense(64) → LeakyReLU(0.1) → BN → Dropout(0.3)
#   Dense(32) → LeakyReLU(0.1) → BN → Dropout(0.3)
#   Dense(16) → LeakyReLU(0.1) → BN → Dropout(0.3)
#   Dense(output_dim)
# ============================================================================
class ConfigurableMLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_sizes, dropouts):
        super().__init__()
        layers = []
        in_d   = input_dim
        for h, d in zip(hidden_sizes, dropouts):
            layers += [
                nn.Linear(in_d, h),
                nn.LeakyReLU(negative_slope=0.1),
                nn.BatchNorm1d(h),
                nn.Dropout(d),
            ]
            in_d = h
        layers.append(nn.Linear(in_d, output_dim))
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

def _train_mlp(X_tr, y_tr, X_va, y_va, in_dim, out_dim, hp,
               epochs=200, patience=10):
    """
    Train one MLP config.  Matches reference:
      • Adam lr=1e-3
      • ReduceLROnPlateau factor=0.5, patience=5, min_lr=1e-6
      • Early stopping patience=10, restore best weights
      • 100 epochs, batch 32
    """
    model      = ConfigurableMLP(in_dim, out_dim, hp['hidden'], hp['dropout']).to(device)
    if n_gpus > 1:
        model  = nn.DataParallel(model)
    optimizer  = optim.Adam(model.parameters(), lr=hp['lr'])
    scheduler  = optim.lr_scheduler.ReduceLROnPlateau(
                     optimizer, factor=0.5, patience=5, min_lr=1e-6)
    criterion  = nn.MSELoss()
    scaler_amp = amp.GradScaler(enabled=_PIN_MEMORY)
    tr_ld      = _make_loader(X_tr, y_tr, hp['batch'], True)
    va_ld      = _make_loader(X_va, y_va, hp['batch'], False)

    best_val   = float('inf')
    best_state = None
    pc         = 0

    for _ in range(epochs):
        model.train()
        for xb, yb in tr_ld:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with amp.autocast(enabled=_PIN_MEMORY):
                loss = criterion(model(xb), yb)
            scaler_amp.scale(loss).backward()
            scaler_amp.step(optimizer)
            scaler_amp.update()

        model.eval()
        vl = 0.0
        with torch.no_grad():
            for xb, yb in va_ld:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                with amp.autocast(enabled=_PIN_MEMORY):
                    vl += criterion(model(xb), yb).item()
        vl /= len(va_ld)
        scheduler.step(vl)

        if vl < best_val:
            best_val   = vl
            pc         = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            pc += 1
            if pc >= patience:
                break

    if best_state:
        model.load_state_dict(best_state)
    return model, best_val

def tune_mlp_for_param(param_name, X_tr, y_tr, X_va, y_va, in_dim, out_dim,
                       epochs=200, patience=10):
    """Grid search (single reference config); returns best model for ONE parameter."""
    grid = _BASE_GRID
    print(f"\n    [{param_name}] hyperparameter search: {len(grid)} configs …")
    best_model = None; best_val = float('inf'); best_hp = None
    for idx, hp in enumerate(grid):
        model, val = _train_mlp(X_tr, y_tr, X_va, y_va, in_dim, out_dim, hp, epochs, patience)
        print(f"      Config {idx+1}/{len(grid)} hidden={hp['hidden']} lr={hp['lr']} → val={val:.6f}")
        if val < best_val:
            best_val = val; best_model = model; best_hp = hp
    print(f"    ✓ [{param_name}] Best: hidden={best_hp['hidden']} lr={best_hp['lr']} val={best_val:.6f}")
    return best_model

def predict_chunk(model, X_chunk):
    model.eval()
    with torch.no_grad(), amp.autocast(enabled=_PIN_MEMORY):
        out = model(torch.tensor(X_chunk, dtype=torch.float32).to(device, non_blocking=True))
    return out.cpu().numpy()

# ============================================================================
# METRICS
# ============================================================================
def calculate_metrics(y_true, y_pred, param_names):
    y_true = sanitize_array(y_true); y_pred = sanitize_array(y_pred)
    return pd.DataFrame([{'Parameter': p,
                          'MSE': mean_squared_error(y_true[:,i], y_pred[:,i]),
                          'R2':  r2_score(y_true[:,i], y_pred[:,i]),
                          'MAE': mean_absolute_error(y_true[:,i], y_pred[:,i])}
                         for i, p in enumerate(param_names)])

def perform_paired_ttest(y_true, y_pred, param_names, pid):
    y_true = sanitize_array(y_true); y_pred = sanitize_array(y_pred)
    rows = []
    for i, pname in enumerate(param_names):
        rv, pv = y_true[:,i], y_pred[:,i]
        mask   = ~np.isnan(rv) & ~np.isnan(pv)
        rv, pv = rv[mask], pv[mask]
        t, p   = ttest_rel(rv, pv) if len(rv) > 1 else (np.nan, np.nan)
        rows.append({'Participant': f'P{pid}', 'Parameter': pname,
                     'T_statistic': t, 'P_value': p,
                     'Significance (α=0.05)': 'Significant' if not np.isnan(p) and p < 0.05 else 'Not Significant'})
    return pd.DataFrame(rows)

# ============================================================================
# PLOTTING
# ============================================================================
def plot_average_trajectory_per_parameter(y_true, y_pred, param_name, output_dir, participant_id):
    y_true = sanitize_array(y_true); y_pred = sanitize_array(y_pred)
    fig, ax = plt.subplots(figsize=(12, 6))
    t = np.arange(len(y_true))
    ax.plot(t, y_true, label='Real Movement Parameter Value',      alpha=0.7, linewidth=1.5, color='blue')
    ax.plot(t, y_pred, label='Predicted Movement Parameter Value', alpha=0.7, linewidth=1.5, linestyle='--', color='orange')
    ax.axhline(np.mean(y_true), color='blue',   linestyle=':', linewidth=1.5,
               label=f'Avg Real: {np.mean(y_true):.3f}')
    ax.axhline(np.mean(y_pred), color='orange', linestyle=':', linewidth=1.5,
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
    r2 = r2_score(yt, yp) if not (np.all(yt==yt[0]) or np.all(yp==yp[0])) else np.nan
    fig, ax = plt.subplots(figsize=(8,8))
    ax.scatter(yt, yp, alpha=0.5, s=30, color='steelblue')
    mn, mx = min(yt.min(), yp.min()), max(yt.max(), yp.max())
    ax.plot([mn,mx],[mn,mx],'r--',linewidth=2,label='Perfect Prediction')
    ax.text(0.05,0.95, f'R²={r2:.3f}' if not np.isnan(r2) else 'R²=N/A',
            transform=ax.transAxes, va='top', fontsize=12, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
    ax.set_xlabel('Real'); ax.set_ylabel('Predicted')
    ax.set_title(f'P{participant_id}: {param_name}', fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(output_dir / f'P{participant_id}_{param_name.replace("/","_")}_scatter.png', dpi=150)
    plt.close()

def plot_windowed_trajectory(y_true, y_pred, param_name, output_dir, participant_id,
                              sfreq=500.0, window_sec=150.0):
    ws  = int(window_sec * sfreq); n = min(len(y_true), len(y_pred)); nw = n // ws
    if nw < 2: return
    yt = sanitize_array(y_true[:nw*ws]).reshape(nw, ws)
    yp = sanitize_array(y_pred[:nw*ws]).reshape(nw, ws)
    t_mean, t_std = yt.mean(1), yt.std(1)
    p_mean, p_std = yp.mean(1), yp.std(1)
    x_ax = np.arange(nw) * window_sec
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(x_ax, t_mean, 'b-o', label='Real (15 s avg)', linewidth=2, markersize=5)
    ax.fill_between(x_ax, t_mean-t_std, t_mean+t_std, alpha=0.18, color='blue')
    ax.plot(x_ax, p_mean, color='orange', linestyle='--', marker='s',
            label='Predicted (15 s avg)', linewidth=2, markersize=5)
    ax.fill_between(x_ax, p_mean-p_std, p_mean+p_std, alpha=0.18, color='orange')
    ax.set_xlabel('Time (seconds)'); ax.set_ylabel(f'{param_name} (mean±std)')
    ax.set_title(f'P{participant_id}: 15 s-Windowed Avg — {param_name}', fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(output_dir / f'P{participant_id}_{param_name.replace("/","_")}_windowed15s.png', dpi=150)
    plt.close()

# ============================================================================
# AGGREGATE INFERENCE  (per-parameter models)
# ============================================================================
def aggregate_predict(models_dict, scalers_dict, X_chunk, param_names):
    """
    Run one dedicated model per individual parameter on a single EEG chunk and
    concatenate predictions column-wise, in `param_names` order.
    scalers_dict : {param_name: (x_sc, y_sc), ...}  where x_sc is a MinMaxScaler.
    """
    parts = []
    for pname in param_names:
        if pname not in models_dict: continue
        x_sc, y_sc = scalers_dict[pname]
        # ★ MinMax-scale the chunk
        X_sc = x_sc.transform(X_chunk)
        raw  = predict_chunk(models_dict[pname], X_sc)
        parts.append(y_sc.inverse_transform(raw))
    return np.concatenate(parts, axis=1) if parts else np.zeros((X_chunk.shape[0], 0))

# ============================================================================
# MAIN PIPELINE
# ============================================================================
def run_pipeline(folder_path, selected_channels, output_dir):
    """
    Per-parameter MLP: one dedicated model per INDIVIDUAL Movement Parameter
    channel (e.g. Fx, Fy, Fz, Px, Py, ... each get their own model), rather
    than one model per Force/Position/Angle group.
    ★ MinMaxScaler on X  +  StandardScaler on y  (per parameter).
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
    preprocessed = {}
    for mat_file in tqdm(file_list, desc='Preprocessing'):
        pid = extract_participant_id(mat_file)
        if pid is None: continue
        kin_data, eeg_data, sfreq, kin_names, eeg_names, kin_sfreq = load_kin_eeg_data(mat_file)
        if kin_data is None: continue
        raw_pca, _, _ = load_and_preprocess_data(eeg_data, eeg_names, sfreq, selected_channels)
        eeg_clean     = raw_pca.get_data()

        bands   = [(4, 8), (9, 11)]
        weights = [3.25, 3.45]
        weighted_erds = extract_weighted_erds(eeg_clean, sfreq, bands, weights)
        all_erds      = weighted_erds[..., np.newaxis]

        param_groups = extract_parameter_groups(kin_data, kin_names)
        if not param_groups:
            print(f"  Skipping P{pid} — no Movement Parameter groups found"); continue

        preprocessed[mat_file] = dict(participant_id=pid, sfreq=sfreq, kin_sfreq=kin_sfreq,
                                       all_erds_features=all_erds, param_groups=param_groups)
        summary = ' | '.join(f"{g}: {d['data'].shape[1]} ch" for g, d in param_groups.items())
        print(f"  ✓ P{pid}: [{summary}]")

    if not preprocessed: print("Nothing preprocessed. Exiting."); return

    pid_to_files = defaultdict(list)
    for mf, pp in preprocessed.items():
        pid_to_files[pp['participant_id']].append(mf)

    def _build_X(pp):
        erds = pp['all_erds_features']
        n    = erds.shape[1]
        return erds[:, :n, :].transpose(1, 0, 2).reshape(n, -1)

    def _evaluate(models_dict, scalers_dict, X_te, y_te, all_param_names, group_of,
                  sfreq_val, pid, prefix):
        chunk_size = 100
        preds_all  = []
        po         = PseudoOnlineBatchIterator(X_te, chunk_size=chunk_size, participant_id=pid)
        t0         = time.time()
        for _, chunk in po:
            preds_all.append(aggregate_predict(models_dict, scalers_dict, chunk, all_param_names))
        print(f"  Prediction: {po.n_batches} chunks in {time.time()-t0:.2f}s")

        y_pred = sanitize_array(np.concatenate(preds_all))
        y_true = sanitize_array(y_te)
        n_min  = min(y_pred.shape[0], y_true.shape[0])
        y_pred, y_true = y_pred[:n_min], y_true[:n_min]

        lat = np.array(po.latencies)
        mean_ms = lat.mean()*1000; rtf = lat.mean()/(chunk_size/sfreq_val)
        print(f"  Latency: mean={mean_ms:.2f} ms  RTF={rtf:.4f}")

        m_df = calculate_metrics(y_true, y_pred, all_param_names)
        m_df['Participant'] = f'P{pid}'
        m_df['Group']       = m_df['Parameter'].map(lambda p: group_of.get(p, 'unknown'))
        m_df = m_df[['Participant','Parameter','Group','MSE','R2','MAE']]

        for i, pname in enumerate(all_param_names):
            plot_average_trajectory_per_parameter(y_true[:,i], y_pred[:,i], pname, output_dir, f'{prefix}_{pid}')
            plot_scatter_per_parameter(y_true[:,i], y_pred[:,i], pname, output_dir, f'{prefix}_{pid}')
            plot_windowed_trajectory(y_true[:,i], y_pred[:,i], pname, output_dir, f'{prefix}_{pid}', sfreq=sfreq_val)

        t_df  = perform_paired_ttest(y_true, y_pred, all_param_names, pid)
        l_df  = pd.DataFrame({'Participant': f'P{pid}',
                              'Chunk': np.arange(len(lat)), 'Latency_ms': lat*1000})
        ls_df = pd.DataFrame({'Participant': [f'P{pid}'], 'Mean_ms': [mean_ms],
                              'Std_ms': [lat.std()*1000], 'Min_ms': [lat.min()*1000],
                              'Max_ms': [lat.max()*1000], 'RTF': [rtf]})
        return m_df, t_df, l_df, ls_df

    ss_metrics, ss_ttests, ss_lat, ss_lat_sum = [], [], [], []
    si_metrics, si_ttests, si_lat, si_lat_sum = [], [], [], []

    # ── PHASE 1: SUBJECT-SPECIFIC ────────────────────────────────────────────
    print(f"\n{'='*80}\nPHASE 1: SUBJECT-SPECIFIC (MLP Per-Parameter)\n{'='*80}")
    for pid in sorted(pid_to_files):
        print(f"\n{'-'*60}\nP{pid}\n{'-'*60}")
        X_list, y_list = [], []
        sfreq_pid = None; names_ref = None; group_of_ref = None
        for mf in pid_to_files[pid]:
            pp   = preprocessed[mf]
            X_f  = _build_X(pp)
            names, y_flat, group_of = flatten_param_groups(pp['param_groups'])
            n    = min(X_f.shape[0], y_flat.shape[0])
            X_list.append(X_f[:n]); y_list.append(y_flat[:n])
            if names_ref is None: names_ref = names; group_of_ref = group_of
            if sfreq_pid is None: sfreq_pid = pp['sfreq']

        X_all = np.concatenate(X_list)
        y_all = np.concatenate(y_list)
        n_total = min(X_all.shape[0], y_all.shape[0])
        X_all = X_all[:n_total]; y_all = y_all[:n_total]

        idx_tr, idx_te = train_test_split(np.arange(n_total), test_size=0.2, random_state=42)
        idx_tr, idx_va = train_test_split(idx_tr, test_size=0.15, random_state=42)
        X_tr, X_va, X_te = X_all[idx_tr], X_all[idx_va], X_all[idx_te]

        # ★ MinMaxScaler on X — fit once, shared across all per-parameter models
        x_sc  = fit_x_scaler(X_tr)
        Xtr_s = x_sc.transform(X_tr); Xva_s = x_sc.transform(X_va)

        models_dict  = {}
        scalers_dict = {}
        for pi, pname in enumerate(names_ref):
            y_tr_p, y_va_p = y_all[idx_tr, pi:pi+1], y_all[idx_va, pi:pi+1]

            # ★ StandardScaler on y — one dedicated scaler per parameter
            y_sc  = StandardScaler().fit(y_tr_p)
            ytr_s = y_sc.transform(y_tr_p); yva_s = y_sc.transform(y_va_p)

            print(f"\n  Training [{pname}] model  (output_dim=1)  Train={X_tr.shape[0]}")
            model = tune_mlp_for_param(pname, Xtr_s, ytr_s, Xva_s, yva_s,
                                        X_all.shape[1], 1)
            models_dict[pname]  = model
            scalers_dict[pname] = (x_sc, y_sc)

        y_te_all = y_all[idx_te]
        m, t, l, ls = _evaluate(models_dict, scalers_dict, X_te, y_te_all,
                                 names_ref, group_of_ref, sfreq_pid, pid, 'SS')
        ss_metrics.append(m); ss_ttests.append(t); ss_lat.append(l); ss_lat_sum.append(ls)
        print(f"\n  Aggregated metrics for P{pid}:")
        print(m.to_string(index=False))

    # ── PHASE 2: SUBJECT-INDEPENDENT ─────────────────────────────────────────
    print(f"\n{'='*80}\nPHASE 2: SUBJECT-INDEPENDENT (MLP Per-Parameter)\n{'='*80}")
    part_splits = {}
    pool_X_tr, pool_X_va = [], []
    pool_y_tr, pool_y_va = [], []
    g_sfreq = None; g_all_names = None; g_group_of = None

    for pid in sorted(pid_to_files):
        X_list, y_list = [], []
        sfreq_pid = None; names_ref = None; group_of_ref = None
        for mf in pid_to_files[pid]:
            pp   = preprocessed[mf]; X_f = _build_X(pp)
            names, y_flat, group_of = flatten_param_groups(pp['param_groups'])
            n    = min(X_f.shape[0], y_flat.shape[0])
            X_list.append(X_f[:n]); y_list.append(y_flat[:n])
            if names_ref is None: names_ref = names; group_of_ref = group_of
            if sfreq_pid is None: sfreq_pid = pp['sfreq']
        X_all = np.concatenate(X_list); y_all = np.concatenate(y_list)
        n_tot = min(X_all.shape[0], y_all.shape[0])
        X_all = X_all[:n_tot]; y_all = y_all[:n_tot]
        idx_tr, idx_te = train_test_split(np.arange(n_tot), test_size=0.2, random_state=42)
        idx_tr, idx_va = train_test_split(idx_tr, test_size=0.15, random_state=42)
        part_splits[pid] = (X_all[idx_te], y_all[idx_te], sfreq_pid)
        pool_X_tr.append(X_all[idx_tr]); pool_y_tr.append(y_all[idx_tr])
        pool_X_va.append(X_all[idx_va]); pool_y_va.append(y_all[idx_va])
        if g_sfreq is None:
            g_sfreq = sfreq_pid; g_all_names = names_ref; g_group_of = group_of_ref

    if pool_X_tr:
        X_gtr = np.concatenate(pool_X_tr); y_gtr = np.concatenate(pool_y_tr)
        X_gva = np.concatenate(pool_X_va); y_gva = np.concatenate(pool_y_va)

        # ★ MinMaxScaler on the pooled global X — fit once, shared across models
        g_x_sc = fit_x_scaler(X_gtr)
        Xgtr_s = g_x_sc.transform(X_gtr); Xgva_s = g_x_sc.transform(X_gva)

        si_models  = {}; si_scalers = {}
        for pi, pname in enumerate(g_all_names):
            y_tr_p, y_va_p = y_gtr[:, pi:pi+1], y_gva[:, pi:pi+1]

            # ★ StandardScaler on the pooled global y — one per parameter
            y_sc  = StandardScaler().fit(y_tr_p)
            ytr_s = y_sc.transform(y_tr_p); yva_s = y_sc.transform(y_va_p)

            print(f"\n  SI [{pname}]: pool train={X_gtr.shape[0]}  val={X_gva.shape[0]}")
            model = tune_mlp_for_param(pname, Xgtr_s, ytr_s, Xgva_s, yva_s,
                                        X_gtr.shape[1], 1)
            si_models[pname]  = model; si_scalers[pname] = (g_x_sc, y_sc)

        for pid in sorted(part_splits):
            X_te, y_te, sfreq_pid = part_splits[pid]
            print(f"\n  Evaluating SI on P{pid} ({X_te.shape[0]} samples)…")
            m, t, l, ls = _evaluate(si_models, si_scalers, X_te, y_te,
                                     g_all_names, g_group_of, sfreq_pid, pid, 'SI')
            si_metrics.append(m); si_ttests.append(t); si_lat.append(l); si_lat_sum.append(ls)

    # ── PHASE 3: EXCEL ───────────────────────────────────────────────────────
    print(f"\n{'='*80}\nPHASE 3: WRITING EXCEL\n{'='*80}")
    excel_path = output_dir / 'mlp_per_parameter_results.xlsx'
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        for tag, metrics, ttests, lat, lat_sum in [
                ('SS', ss_metrics, ss_ttests, ss_lat, ss_lat_sum),
                ('SI', si_metrics, si_ttests, si_lat, si_lat_sum)]:
            if not metrics: continue
            all_m = pd.concat(metrics, ignore_index=True)
            all_m.to_excel(writer, sheet_name=f'{tag}_All_Metrics', index=False)
            all_m.groupby(['Group','Parameter'])[['MSE','R2','MAE']].mean().reset_index()\
                 .to_excel(writer, sheet_name=f'{tag}_Avg_By_Group_Param', index=False)
            all_m.groupby('Group')[['MSE','R2','MAE']].mean().reset_index()\
                 .to_excel(writer, sheet_name=f'{tag}_Avg_By_Group', index=False)
            pd.DataFrame({'Metric':['MSE','R2','MAE'],
                          'Mean': [all_m[m].mean() for m in ['MSE','R2','MAE']],
                          'Std':  [all_m[m].std()  for m in ['MSE','R2','MAE']],
                          'Min':  [all_m[m].min()  for m in ['MSE','R2','MAE']],
                          'Max':  [all_m[m].max()  for m in ['MSE','R2','MAE']]})\
              .to_excel(writer, sheet_name=f'{tag}_Overall_Summary', index=False)
            if ttests: pd.concat(ttests, ignore_index=True).to_excel(writer, sheet_name=f'{tag}_TTest', index=False)
            if lat:    pd.concat(lat,    ignore_index=True).to_excel(writer, sheet_name=f'{tag}_Latency', index=False)
            if lat_sum:pd.concat(lat_sum,ignore_index=True).to_excel(writer, sheet_name=f'{tag}_LatSummary', index=False)
    print(f"Saved → {excel_path}")

# ============================================================================
# ENTRY POINT
# ============================================================================
if __name__ == "__main__":
    folder_path       = "..\cmt\data"
    selected_channels = ['C3', 'CP1', 'CP2', 'Cz', 'FC2', 'FC6', 'Fp1', 'P3', 'C4']
    output_dir        = "..\cmt\output_directory"
    run_pipeline(folder_path, selected_channels, output_dir)