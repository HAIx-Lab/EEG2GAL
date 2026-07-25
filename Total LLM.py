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
from tqdm.auto import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torch.cuda.amp as amp
from scipy.stats import ttest_rel
from scipy.signal import savgol_filter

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
# TRANSFORMER HYPERPARAMETER SEARCH SPACE
# ============================================================================
TRANSFORMER_HPARAM_GRID = [
    # {'d_model': 128, 'nhead': 4, 'layers': 4, 'ffn': 512,  'dropout': 0.30, 'lr': 1e-4, 'batch': 1024},
    # {'d_model': 16, 'nhead': 2, 'layers': 2, 'ffn': 128, 'dropout': 0.3, 'lr': 1e-4, 'batch': 1024},
    {'d_model': 32,  'nhead': 4, 'layers': 4, 'ffn': 256,  'dropout': 0.3, 'lr': 1e-3, 'batch': 1024}
]

# ============================================================================
# ERDS BANDS
# ============================================================================
DEFAULT_ERDS_BANDS = [
    (0.5, 4,  1.0, 'delta'),
    (4,   8,  2.5, 'theta'),
    (8,  12,  3.0, 'mu'),
    (13, 30,  1.0, 'beta'),
]

# ============================================================================
# PSEUDO-ONLINE BATCH ITERATOR  (unchanged)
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
# HELPERS  (unchanged)
# ============================================================================
def flatten_nested_list(nested_list):
    flat = []
    for item in nested_list:
        flat.extend(flatten_nested_list(item)) if isinstance(item, (list, np.ndarray)) \
            else flat.append(item)
    return flat

def clean_name(name):
    return name.strip().replace('\u200b', '').replace('\u00a0', '').upper()

def sanitize_array(arr, clip=1e6):
    arr = np.asarray(arr, dtype=np.float64)
    return np.clip(np.nan_to_num(arr, nan=0., posinf=clip, neginf=-clip), -clip, clip)

# ============================================================================
# DATA LOADING  (unchanged)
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
    kin_sfreq = float(kin['samplingrate'][0, 0]) if 'samplingrate' in kin.dtype.names else 500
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
    return mne.io.RawArray(pc.T, mne.create_info([f'PC{i+1}' for i in range(n_pca)], sfreq, 'eeg')), \
           None, pca

# ============================================================================
# ERDS  (unchanged)
# ============================================================================
def extract_erds_weighted(eeg_data, sfreq, baseline_period=(0, 0.1), erds_bands=None):
    if erds_bands is None: erds_bands = DEFAULT_ERDS_BANDS
    bl    = int(baseline_period[1] * sfreq)
    bands = []
    
    from scipy.signal import hilbert

    for low, high, weight, _ in erds_bands:
        f  = mne.filter.filter_data(eeg_data, sfreq, low, high, verbose=False)
        # Instantaneous power — always positive, no near-zero baseline issue
        power = np.abs(hilbert(f, axis=1)) ** 2
        b     = np.mean(power[:, :bl], axis=1, keepdims=True)
        b     = np.where(b < 1e-30, 1e-30, b)
        bands.append((power - b) / b * weight)

    return np.stack(bands, axis=-1)   # (n_ch, n_times, n_bands)

# ============================================================================
# Movement Parameter SMOOTHING  (unchanged)
# ============================================================================
def convolve_smooth(data, kernel_size=11, kernel_type='gaussian'):
    if kernel_size < 3: return data.copy()
    if kernel_size % 2 == 0: kernel_size += 1
    if kernel_type == 'hann':
        k = np.hanning(kernel_size)
    elif kernel_type == 'hamming':
        k = np.hamming(kernel_size)
    elif kernel_type == 'gaussian':
        s = kernel_size / 6.0; x = np.arange(kernel_size) - kernel_size // 2
        k = np.exp(-0.5 * (x / s) ** 2)
    else:
        k = np.ones(kernel_size)
    k /= k.sum()
    sq  = data.ndim == 1
    dat = data[:, np.newaxis] if sq else data
    out = np.empty_like(dat)
    for col in range(dat.shape[1]):
        p = np.pad(dat[:, col], kernel_size // 2, mode='reflect')
        out[:, col] = np.convolve(p, k, 'valid')[:dat.shape[0]]
    return out.squeeze() if sq else out

# ============================================================================
# PRIMARY Movement Parameter PARAMETER EXTRACTION  (no derivation)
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
    nf = np = na = 0
    if force_idx:
        parts.append(kin_data[:, force_idx]); names.extend(force_ch); nf = len(force_idx)
    if pos_idx:
        parts.append(kin_data[:, pos_idx]);   names.extend(pos_ch);   np = len(pos_idx)
    if ang_idx:
        parts.append(kin_data[:, ang_idx]);   names.extend(ang_ch);   na = len(ang_idx)
    else:
        ns = parts[0].shape[0] if parts else kin_data.shape[0]
        parts.append(np_.zeros((ns, 1))); names.append('AngleEstimate'); na = 1
    primary_data = np_.concatenate(parts, axis=1) if parts else np_.zeros((kin_data.shape[0], 0))
    param_info   = {'force':    {'start': 0,    'end': nf,       'channels': force_ch or []},
                    'position': {'start': nf,   'end': nf+np,    'channels': pos_ch or []},
                    'angle':    {'start': nf+np, 'end': nf+np+na,
                                 'channels': ang_ch if ang_idx else ['AngleEstimate']}}
    return primary_data, names, param_info

import numpy as np_ ; np_ = np   # alias so function body can use np without shadowing

from mpl_toolkits.mplot3d import Axes3D

def plot_predicted_coordinates_3d(
        y_pred,
        param_names,
        output_dir,
        participant_id):

    # ---------------------------------------------------------
    # Find exact coordinate columns
    # ---------------------------------------------------------
    pmap = {name: i for i, name in enumerate(param_names)}

    required = [
        'Px2', 'Py2', 'Pz2',
        'Px3', 'Py3', 'Pz3'
    ]

    missing = [p for p in required if p not in pmap]

    if missing:
        print(f"Missing coordinate columns: {missing}")
        return

    finger_coords = {
        'IndexFinger_2': (
            pmap['Px2'],
            pmap['Py2'],
            pmap['Pz2']
        ),
        'Thumb_3': (
            pmap['Px3'],
            pmap['Py3'],
            pmap['Pz3']
        )
    }

    # ---------------------------------------------------------
    # Arithmetic skip = keep ~20% of points
    # Example:
    # N=40 -> 4,8,12,...,40
    # ---------------------------------------------------------
    N = len(y_pred)

    desired_points = max(1, int(N * 0.20))

    step = max(1, N // desired_points)

    indices = np.arange(step - 1, N, step)

    for finger_name, (x_idx, y_idx, z_idx) in finger_coords.items():

        sampled = y_pred[indices]

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

        ax.scatter(
            sampled[:, x_idx],
            sampled[:, y_idx],
            sampled[:, z_idx],
            s=15,
            alpha=0.8
        )

        ax.set_xlabel('X Coordinate')
        ax.set_ylabel('Y Coordinate')
        ax.set_zlabel('Z Coordinate')

        ax.set_title(
            f'{participant_id} - {finger_name} Predicted Position',
            fontweight='bold'
        )

        plt.tight_layout()

        plt.savefig(
            output_dir /
            f'{participant_id}_{finger_name}_Predicted3DScatter.png',
            dpi=300,
            bbox_inches='tight'
        )

        plt.close()
# ============================================================================
# SEQUENCE PREPARATION  (unchanged)
# ============================================================================
def prepare_sequences(X, y, seq_length):
    Xs, ys = [], []
    for i in range(len(X) - seq_length):
        Xs.append(X[i:i+seq_length]); ys.append(y[i+seq_length])
    return np.array(Xs), np.array(ys)

# ============================================================================
# TRANSFORMER MODEL  (unchanged architecture)
# ============================================================================
class BandGate(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.gate = nn.Parameter(torch.ones(input_dim))
    def forward(self, x):
        return x * torch.sigmoid(self.gate)

class PreNormTransformerLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn  = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ffn   = nn.Sequential(nn.Linear(d_model, dim_feedforward), nn.GELU(),
                                   nn.Dropout(dropout),
                                   nn.Linear(dim_feedforward, d_model), nn.Dropout(dropout))
    def forward(self, x):
        xn = self.norm1(x); a, _ = self.attn(xn, xn, xn); x = x + a
        return x + self.ffn(self.norm2(x))

class TimeWindowTransformer(nn.Module):
    def __init__(self, input_dim, seq_length, output_dim,
                 d_model=128, nhead=8, num_layers=4,
                 dim_feedforward=512, dropout=0.3, window_size=5):
        super().__init__()
        assert seq_length % window_size == 0
        self.window_size = window_size
        self.num_tokens  = seq_length // window_size
        self.band_gate       = BandGate(input_dim)
        self.input_proj      = nn.Linear(input_dim, d_model)
        self.window_proj     = nn.Linear(d_model, d_model)
        self.pos_embedding   = nn.Parameter(torch.randn(1, self.num_tokens, d_model) * 0.02)
        self.layers          = nn.ModuleList(
            [PreNormTransformerLayer(d_model, nhead, dim_feedforward, dropout)
             for _ in range(num_layers)])
        self.final_norm      = nn.LayerNorm(d_model)
        self.smooth_conv     = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.attn_pool       = nn.Linear(d_model, 1)
        self.head            = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, d_model // 4), nn.GELU(),
            nn.utils.weight_norm(nn.Linear(d_model // 4, output_dim)))

    def forward(self, x):
        B, T, C = x.shape
        x       = self.band_gate(x)
        x       = self.input_proj(x)
        tokens  = x.view(B, self.num_tokens, self.window_size, -1).mean(dim=2)
        tokens  = self.window_proj(tokens) + self.pos_embedding
        for layer in self.layers:
            tokens = layer(tokens)
        tokens = self.final_norm(tokens)
        tokens = self.smooth_conv(tokens.transpose(1,2)).transpose(1,2)
        w      = torch.softmax(self.attn_pool(tokens), dim=1)
        return self.head((w * tokens).sum(dim=1))

# ============================================================================
# TRAINING — SINGLE CONFIG
# ============================================================================
def _make_loader(X, y, batch_size, shuffle):
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                       torch.tensor(y, dtype=torch.float32))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      pin_memory=_PIN_MEMORY, num_workers=_NUM_WORKERS,
                      persistent_workers=(_NUM_WORKERS > 0),
                      prefetch_factor=2 if _NUM_WORKERS > 0 else None)

def _train_single_config(X_tr, y_tr, X_va, y_va, input_dim, output_dim,
                          seq_length, hp, num_epochs=80, patience=10):
    window_size = hp.get('window', 5)
    if seq_length % window_size != 0:
        window_size = 5  # fallback

    model = TimeWindowTransformer(input_dim, seq_length, output_dim,
                                   d_model=hp['d_model'], nhead=hp['nhead'],
                                   num_layers=hp['layers'], dim_feedforward=hp['ffn'],
                                   dropout=hp['dropout'], window_size=window_size).to(device)
    if n_gpus > 1:
        model = nn.DataParallel(model)

    criterion  = nn.HuberLoss(delta=1.0)
    optimizer  = optim.AdamW(model.parameters(), lr=hp['lr'], weight_decay=1e-3, amsgrad=True)
    tr_loader  = _make_loader(X_tr, y_tr, hp['batch'], True)
    va_loader  = _make_loader(X_va, y_va, hp['batch'], False)
    scheduler  = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=hp['lr'],
                     steps_per_epoch=len(tr_loader), epochs=num_epochs,
                     pct_start=0.1, anneal_strategy='cos')
    scaler_amp = amp.GradScaler(enabled=_PIN_MEMORY)

    best_val  = float('inf'); best_state = None; patience_c = 0
    
    epoch_bar = tqdm(
    range(num_epochs),
    desc="Training",
    unit="epoch",
    colour="blue"
    )

    for epoch in epoch_bar:
        model.train()
        for xb, yb in tr_loader:
            xb = xb.to(device, non_blocking=True); yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with amp.autocast(enabled=_PIN_MEMORY):
                loss = criterion(model(xb), yb)
            scaler_amp.scale(loss).backward()
            scaler_amp.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler_amp.step(optimizer); scaler_amp.update(); scheduler.step()

        model.eval(); val_loss = 0.0
        with torch.no_grad():
            for xb, yb in va_loader:
                xb = xb.to(device, non_blocking=True); yb = yb.to(device, non_blocking=True)
                with amp.autocast(enabled=_PIN_MEMORY):
                    val_loss += criterion(model(xb), yb).item()
        val_loss /= len(va_loader)

        if val_loss < best_val:
            best_val = val_loss; patience_c = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_c += 1
            if patience_c >= patience: break

    if best_state: model.load_state_dict(best_state)
    return model, best_val

def tune_and_train(X_tr, y_tr, X_va, y_va, input_dim, output_dim, seq_length,
                   grid=None, num_epochs=80, patience=10):
    """Grid search over TRANSFORMER_HPARAM_GRID; returns best model."""
    if grid is None: grid = TRANSFORMER_HPARAM_GRID
    best_model = None; best_val = float('inf'); best_hp = None
    print(f"\n  Hyperparameter search: {len(grid)} configs …")
    for idx, hp in enumerate(grid):
        print(f"    [{idx+1}/{len(grid)}] d_model={hp['d_model']} nhead={hp['nhead']} "
              f"layers={hp['layers']} lr={hp['lr']}")
        model, val = _train_single_config(X_tr, y_tr, X_va, y_va,
                                           input_dim, output_dim, seq_length,
                                           hp, num_epochs, patience)
        print(f"      → val_loss={val:.6f}")
        if val < best_val:
            best_val = val; best_model = model; best_hp = hp
    print(f"\n  ✓ Best: d_model={best_hp['d_model']} nhead={best_hp['nhead']} "
          f"layers={best_hp['layers']}  val_loss={best_val:.6f}")
    return best_model

# ============================================================================
# METRICS  (unchanged)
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
                     'Significance (α=0.05)': 'Significant' if (not np.isnan(p) and p < 0.05)
                     else 'Not Significant'})
    return pd.DataFrame(rows)

# ============================================================================
# PLOTTING
# ============================================================================
def plot_average_trajectory_per_parameter(y_true, y_pred, param_name, output_dir, participant_id):
    y_true = sanitize_array(y_true); y_pred = sanitize_array(y_pred)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(np.arange(len(y_true)), y_true, label='Real Movement Parameter Values',      alpha=0.7, linewidth=1.5, color='blue')
    ax.plot(np.arange(len(y_pred)), y_pred, label='Predicted Movement Parameter Values', alpha=0.7, linewidth=1.5,
            linestyle='--', color='orange')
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
    yt = np.asarray(y_true, np.float64); yp = np.asarray(y_pred, np.float64)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if mask.sum() == 0: return
    yt = np.clip(yt[mask], -1e6, 1e6); yp = np.clip(yp[mask], -1e6, 1e6)
    r2 = r2_score(yt, yp) if not (np.all(yt==yt[0]) or np.all(yp==yp[0])) else np.nan
    fig, ax = plt.subplots(figsize=(8,8))
    ax.scatter(yt, yp, alpha=0.5, s=30, color='steelblue')
    mn, mx = min(yt.min(), yp.min()), max(yt.max(), yp.max())
    ax.plot([mn,mx],[mn,mx],'r--',linewidth=2,label='Perfect Prediction')
    ax.text(0.05,0.95, f'R² = {r2:.3f}' if not np.isnan(r2) else 'R² = N/A',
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
    """Divide into 15-second windows, average each window, plot mean ± std."""
    ws  = int(window_sec * sfreq)
    n   = min(len(y_true), len(y_pred))
    nw  = n // ws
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
    ax.set_xlabel('Time (seconds)'); ax.set_ylabel(f'{param_name} (mean ± std)')
    ax.set_title(f'P{participant_id}: 15 s-Windowed Avg Trajectory — {param_name}',
                 fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / f'P{participant_id}_{param_name.replace("/","_")}_windowed15s.png', dpi=150)
    plt.close()

# ============================================================================
# MAIN PIPELINE
# ============================================================================
def run_pipeline(folder_path, selected_channels, output_dir,
                 seq_length=50, erds_bands=None,
                 train_epochs=80, train_patience=10):
    if erds_bands is None: erds_bands = DEFAULT_ERDS_BANDS
    folder     = Path(folder_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    file_list  = sorted(folder.glob('*.mat'))
    if not file_list:
        print(f"No .mat files in {folder_path}"); return
    print(f"Found {len(file_list)} .mat file(s)\n")

    # ── PHASE 0: PREPROCESS ──────────────────────────────────────────────────
    print(f"{'='*80}\nPHASE 0: PREPROCESSING\n{'='*80}")
    preprocessed = {}
    for mat_file in tqdm(file_list, desc='Preprocessing'):
        pid = extract_participant_id(mat_file)
        if pid is None: continue
        kin_data, eeg_data, sfreq, kin_names, eeg_names, kin_sfreq = load_kin_eeg_data(mat_file)
        if kin_data is None: continue
        raw_pca, _, _ = load_and_preprocess_data(eeg_data, eeg_names, sfreq, selected_channels)
        eeg_clean     = raw_pca.get_data()
        all_erds      = extract_erds_weighted(eeg_clean, sfreq, erds_bands=erds_bands)
        primary_data, primary_names, param_info = extract_primary_kinetic_parameters(
            kin_data, kin_names)
        param_info['kin_sfreq'] = kin_sfreq
        preprocessed[mat_file] = dict(participant_id=pid, sfreq=sfreq, kin_sfreq=kin_sfreq,
                                       all_erds_features=all_erds,
                                       primary_data=primary_data, primary_names=primary_names,
                                       param_info=param_info)
        print(f"  ✓ P{pid}: {primary_data.shape[1]} primary params [{', '.join(primary_names)}]")

    if not preprocessed: print("Nothing preprocessed. Exiting."); return

    pid_to_files = defaultdict(list)
    for mf, pp in preprocessed.items():
        pid_to_files[pp['participant_id']].append(mf)

    def _build_XY_seq(pp):
        erds   = pp['all_erds_features']
        y_prim = pp['primary_data']
        n      = min(erds.shape[1], y_prim.shape[0])
        X_flat = erds[:, :n, :].transpose(1,0,2).reshape(n, -1)
        y      = y_prim[:n, :]
        if len(X_flat) <= seq_length: return None, None
        X_seq, y_seq = prepare_sequences(X_flat, y, seq_length)
        return X_seq, y_seq

    def _evaluate(model, X_te, y_te, pnames, sfreq_val, pid, x_sc, y_sc, prefix):
        preds = []
        po    = PseudoOnlineBatchIterator(X_te, chunk_size=512, participant_id=pid)
        model.eval()
        with torch.no_grad():
            for _, batch in po:
                xb = x_sc.transform(batch.reshape(batch.shape[0], -1))
                xb = xb.reshape(batch.shape[0], seq_length, -1)
                xb_t = torch.tensor(xb, dtype=torch.float32).to(device)
                with amp.autocast(enabled=_PIN_MEMORY):
                    out = model(xb_t)
                raw = out.cpu().numpy()
                preds.append(y_sc.inverse_transform(raw))

        y_pred = sanitize_array(np.concatenate(preds)); y_true = sanitize_array(y_te[:y_pred.shape[0]])
        n_min  = min(y_pred.shape[0], y_true.shape[0])
        y_pred, y_true = y_pred[:n_min], y_true[:n_min]
        lat = np.array(po.latencies)
        mean_ms = lat.mean()*1000; rtf = lat.mean()/(512/sfreq_val)
        print(f"  Latency: mean={mean_ms:.2f} ms  RTF={rtf:.4f}")

        m_df                = calculate_metrics(y_true, y_pred, pnames)
        m_df['Participant'] = f'P{pid}'
        m_df                = m_df[['Participant','Parameter','MSE','R2','MAE']]

        for i, pname in enumerate(pnames):
            plot_average_trajectory_per_parameter(y_true[:,i], y_pred[:,i], pname, output_dir, f'{prefix}_{pid}')
            plot_scatter_per_parameter(y_true[:,i], y_pred[:,i], pname, output_dir, f'{prefix}_{pid}')
            plot_windowed_trajectory(y_true[:,i], y_pred[:,i], pname, output_dir, f'{prefix}_{pid}', sfreq=sfreq_val)
            plot_predicted_coordinates_3d(y_pred, pnames, output_dir, f'P{pid}')


        t_df  = perform_paired_ttest(y_true, y_pred, pnames, pid)
        l_df  = pd.DataFrame({'Participant': f'P{pid}', 'Chunk': np.arange(len(lat)), 'Latency_ms': lat*1000})
        ls_df = pd.DataFrame({'Participant': [f'P{pid}'], 'Mean_ms': [mean_ms],
                              'Std_ms': [lat.std()*1000], 'Min_ms': [lat.min()*1000],
                              'Max_ms': [lat.max()*1000], 'RTF': [rtf]})
        return m_df, t_df, l_df, ls_df

    ss_metrics, ss_ttests, ss_lat, ss_lat_sum = [], [], [], []
    si_metrics, si_ttests, si_lat, si_lat_sum = [], [], [], []

    # ── PHASE 1: SUBJECT-SPECIFIC ────────────────────────────────────────────
    print(f"\n{'='*80}\nPHASE 1: SUBJECT-SPECIFIC (Transformer Primary Only)\n{'='*80}")
    for pid in sorted(pid_to_files):
        Xs, Ys = [], []
        pnames = sfreq_pid = None
        for mf in pid_to_files[pid]:
            Xq, yq = _build_XY_seq(preprocessed[mf])
            if Xq is None: continue
            Xs.append(Xq); Ys.append(yq)
            if pnames is None:
                pnames    = preprocessed[mf]['primary_names']
                sfreq_pid = preprocessed[mf]['sfreq']
        if not Xs: continue
        X_all = np.concatenate(Xs); y_all = np.concatenate(Ys)
        X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=0.2, random_state=42)
        X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.15, random_state=42)
        print(f"\n  P{pid}: Train={X_tr.shape[0]} Val={X_va.shape[0]} Test={X_te.shape[0]}")

        # Standardise on flat representation for scaler; model receives 3-D
        flat_tr = X_tr.reshape(X_tr.shape[0], -1)
        x_sc    = StandardScaler().fit(flat_tr)
        y_sc    = StandardScaler().fit(y_tr)
        Xtr_s   = x_sc.transform(flat_tr).reshape(X_tr.shape)
        Xva_s   = x_sc.transform(X_va.reshape(X_va.shape[0],-1)).reshape(X_va.shape)
        ytr_s   = y_sc.transform(y_tr); yva_s = y_sc.transform(y_va)

        model = tune_and_train(Xtr_s, ytr_s, Xva_s, yva_s,
                               X_all.shape[2], y_all.shape[1], seq_length,
                               num_epochs=train_epochs, patience=train_patience)
        m, t, l, ls = _evaluate(model, X_te, y_te, pnames, sfreq_pid, pid, x_sc, y_sc, 'SS')
        ss_metrics.append(m); ss_ttests.append(t); ss_lat.append(l); ss_lat_sum.append(ls)
        print(m.to_string(index=False))

    # # ── PHASE 2: SUBJECT-INDEPENDENT ─────────────────────────────────────────
    # print(f"\n{'='*80}\nPHASE 2: SUBJECT-INDEPENDENT (Transformer Primary Only)\n{'='*80}")
    # part_splits = {}
    # Xgtr, ygtr, Xgva, ygva = [], [], [], []
    # g_in = g_out = g_seq = None; g_xsc = g_ysc = None; g_sfreq = None

    # for pid in sorted(pid_to_files):
    #     Xs, Ys, pnames, sfreq_pid = [], [], None, None
    #     for mf in pid_to_files[pid]:
    #         Xq, yq = _build_XY_seq(preprocessed[mf])
    #         if Xq is None: continue
    #         Xs.append(Xq); Ys.append(yq)
    #         if pnames is None:
    #             pnames = preprocessed[mf]['primary_names']; sfreq_pid = preprocessed[mf]['sfreq']
    #     if not Xs: continue
    #     X_all = np.concatenate(Xs); y_all = np.concatenate(Ys)
    #     X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=0.2, random_state=42)
    #     X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.15, random_state=42)
    #     part_splits[pid] = (X_te, y_te, pnames, sfreq_pid)
    #     Xgtr.append(X_tr); ygtr.append(y_tr); Xgva.append(X_va); ygva.append(y_va)
    #     if g_in is None:
    #         g_in = X_all.shape[2]; g_out = y_all.shape[1]; g_seq = seq_length; g_sfreq = sfreq_pid

    # if Xgtr:
    #     Xgtr = np.concatenate(Xgtr); ygtr = np.concatenate(ygtr)
    #     Xgva = np.concatenate(Xgva); ygva = np.concatenate(ygva)
    #     flat_gtr = Xgtr.reshape(Xgtr.shape[0], -1)
    #     g_xsc    = StandardScaler().fit(flat_gtr)
    #     g_ysc    = StandardScaler().fit(ygtr)
    #     Xgtr_s   = g_xsc.transform(flat_gtr).reshape(Xgtr.shape)
    #     Xgva_s   = g_xsc.transform(Xgva.reshape(Xgva.shape[0],-1)).reshape(Xgva.shape)
    #     ygtr_s   = g_ysc.transform(ygtr); ygva_s = g_ysc.transform(ygva)
    #     print(f"  Global: train={Xgtr.shape[0]}  val={Xgva.shape[0]}")
    #     si_model = tune_and_train(Xgtr_s, ygtr_s, Xgva_s, ygva_s, g_in, g_out, g_seq,
    #                               num_epochs=train_epochs, patience=train_patience)
    #     for pid in sorted(part_splits):
    #         X_te, y_te, pnames, sfreq_pid = part_splits[pid]
    #         print(f"\n  Evaluating SI on P{pid} ({X_te.shape[0]} sequences)…")
    #         m, t, l, ls = _evaluate(si_model, X_te, y_te, pnames, sfreq_pid, pid, g_xsc, g_ysc, 'SI')
    #         si_metrics.append(m); si_ttests.append(t); si_lat.append(l); si_lat_sum.append(ls)

    # # ── PHASE 3: EXCEL ───────────────────────────────────────────────────────
    # print(f"\n{'='*80}\nPHASE 3: WRITING EXCEL\n{'='*80}")
    # excel_path = output_dir / 'transformer_primary_only_results.xlsx'
    # with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
    #     for tag, metrics, ttests, lat, lat_sum in [
    #             ('SS', ss_metrics, ss_ttests, ss_lat, ss_lat_sum),
    #             ('SI', si_metrics, si_ttests, si_lat, si_lat_sum)]:
    #         if not metrics: continue
    #         all_m = pd.concat(metrics, ignore_index=True)
    #         all_m.to_excel(writer, sheet_name=f'{tag}_All_Metrics', index=False)
    #         all_m.groupby('Parameter')[['MSE','R2','MAE']].mean().reset_index()\
    #              .to_excel(writer, sheet_name=f'{tag}_Avg_By_Parameter', index=False)
    #         pd.DataFrame({'Metric':['MSE','R2','MAE'],
    #                       'Mean':[all_m[m].mean() for m in ['MSE','R2','MAE']],
    #                       'Std': [all_m[m].std()  for m in ['MSE','R2','MAE']],
    #                       'Min': [all_m[m].min()  for m in ['MSE','R2','MAE']],
    #                       'Max': [all_m[m].max()  for m in ['MSE','R2','MAE']]})\
    #           .to_excel(writer, sheet_name=f'{tag}_Overall_Summary', index=False)
    #         if ttests: pd.concat(ttests, ignore_index=True).to_excel(writer, sheet_name=f'{tag}_TTest', index=False)
    #         if lat:    pd.concat(lat, ignore_index=True).to_excel(writer, sheet_name=f'{tag}_Latency', index=False)
    #         if lat_sum:pd.concat(lat_sum, ignore_index=True).to_excel(writer, sheet_name=f'{tag}_LatSummary', index=False)
    # print(f"Saved → {excel_path}")

# ============================================================================
# ENTRY POINT
# ============================================================================
if __name__ == "__main__":
    folder_path       = "..\cmt\data"
    selected_channels = ['C3', 'CP1', 'CP2', 'Cz', 'FC2', 'FC6', 'Fp1', 'P3', 'C4']
    output_dir        = "..\cmt\output_directory"
    custom_erds_bands = [
        (0.5, 4, 1.0, 'delta'), (4, 8, 1.25, 'theta'),
        (8, 12, 1.5, 'mu'),     (13, 30, 1.0, 'beta'),
    ]
    run_pipeline(folder_path, selected_channels, output_dir,
                 seq_length=50, erds_bands=custom_erds_bands,
                 train_epochs=80, train_patience=10)