import scipy.io
import numpy as np
import mne
from pathlib import Path
import os
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error  
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
import re
from mne.preprocessing import ICA
from mne_icalabel import label_components
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import warnings
import time
from tqdm import tqdm
from collections import defaultdict
warnings.filterwarnings('ignore')

from scipy.stats import ttest_rel

# ============================================================================
# PLS HYPERPARAMETER — n_components search range
# ============================================================================
PLS_N_COMPONENTS_RANGE = list(range(2, 21))   # 2 … 20 components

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
    return name.strip().replace('\u200b','').replace('\u00a0','').upper()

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
    remove_artifact(raw)
    pc = PCA(n_components=n_pca).fit_transform(sel)
    return mne.io.RawArray(pc.T,
           mne.create_info([f'PC{i+1}' for i in range(n_pca)], sfreq, 'eeg')), None, None

# ============================================================================
# ERDS
# ============================================================================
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

# ============================================================================
# PRIMARY KINEMATIC PARAMETER EXTRACTION  (unchanged — no derivation)
# ============================================================================
def extract_primary_kinetic_parameters(kin_data, kin_names):
    kin_upper = [n.upper() for n in kin_names]
    force_idx, pos_idx, ang_idx = [], [], []
    force_ch,  pos_ch,  ang_ch  = [], [], []
    for i, name in enumerate(kin_upper):
        if 'FORCE' in name or 'F_' in name or (name.startswith('F') and len(name)<=3):
            force_idx.append(i); force_ch.append(kin_names[i])
        elif 'POSITION' in name or 'POS' in name or any(x in name for x in ['X_','Y_','Z_']):
            pos_idx.append(i);   pos_ch.append(kin_names[i])
        elif 'ANGLE' in name or 'THETA' in name or 'ROT' in name:
            ang_idx.append(i);   ang_ch.append(kin_names[i])
    parts, names = [], []
    if force_idx: parts.append(kin_data[:, force_idx]); names.extend(force_ch)
    if pos_idx:   parts.append(kin_data[:, pos_idx]);   names.extend(pos_ch)
    if ang_idx:   parts.append(kin_data[:, ang_idx]);   names.extend(ang_ch)
    else:
        ns = parts[0].shape[0] if parts else kin_data.shape[0]
        parts.append(np.zeros((ns, 1))); names.append('AngleEstimate')
    primary_data = np.concatenate(parts, axis=1) if parts else np.zeros((kin_data.shape[0], 0))
    return primary_data, names

# ============================================================================
# PLS HYPERPARAMETER TUNING — cross-validated n_components selection
# ============================================================================
def tune_pls_n_components(X_tr, y_tr, n_components_range=None, cv=5):
    """
    Select the optimal number of PLS components by leave-out CV on R².
    Returns best fitted PLSRegression.
    """
    if n_components_range is None:
        n_components_range = PLS_N_COMPONENTS_RANGE
    max_nc = min(X_tr.shape[0] - 1, X_tr.shape[1], max(n_components_range))
    candidates = [nc for nc in n_components_range if nc <= max_nc]
    if not candidates:
        candidates = [min(max_nc, 2)]

    best_nc = candidates[0]; best_r2 = -np.inf
    print(f"\n    PLS n_components CV search over {candidates} …")
    for nc in tqdm(candidates, desc='PLS CV', leave=False):
        pls  = PLSRegression(n_components=nc, max_iter=500, tol=1e-6)
        # CV on single-output or multi-output: use neg_mean_squared_error as proxy
        scores = cross_val_score(pls, X_tr, y_tr, cv=min(cv, X_tr.shape[0]//nc + 1),
                                 scoring='r2', error_score='raise')
        mean_r2 = scores.mean()
        print(f"      nc={nc:3d}  CV R²={mean_r2:.4f}")
        if mean_r2 > best_r2:
            best_r2 = mean_r2; best_nc = nc

    print(f"    ✓ Best n_components={best_nc}  CV R²={best_r2:.4f}")
    pls_final = PLSRegression(n_components=best_nc, max_iter=500, tol=1e-6)
    pls_final.fit(X_tr, y_tr)
    return pls_final, best_nc, best_r2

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
    y_true = sanitize_array(y_true); y_pred = sanitize_array(y_pred); rows = []
    for i, pname in enumerate(param_names):
        rv, pv = y_true[:,i], y_pred[:,i]
        mask   = ~np.isnan(rv) & ~np.isnan(pv); rv, pv = rv[mask], pv[mask]
        t, p   = ttest_rel(rv, pv) if len(rv) > 1 else (np.nan, np.nan)
        rows.append({'Participant': f'P{pid}', 'Parameter': pname, 'T_statistic': t, 'P_value': p,
                     'Significance (α=0.05)': 'Significant' if not np.isnan(p) and p<0.05 else 'Not Significant'})
    return pd.DataFrame(rows)

# ============================================================================
# PLOTTING
# ============================================================================
def plot_average_trajectory_per_parameter(y_true, y_pred, param_name, output_dir, participant_id):
    y_true = sanitize_array(y_true); y_pred = sanitize_array(y_pred)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(np.arange(len(y_true)), y_true, label='Real', alpha=0.7, linewidth=1.5, color='blue')
    ax.plot(np.arange(len(y_pred)), y_pred, label='Predicted', alpha=0.7, linewidth=1.5,
            linestyle='--', color='orange')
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
                              sfreq=500.0, window_sec=15.0):
    """Divide into 15-second windows, average each, plot mean ± std."""
    ws = int(window_sec * sfreq); n = min(len(y_true), len(y_pred)); nw = n // ws
    if nw < 2: return
    yt = sanitize_array(y_true[:nw*ws]).reshape(nw, ws)
    yp = sanitize_array(y_pred[:nw*ws]).reshape(nw, ws)
    t_mean, t_std = yt.mean(1), yt.std(1); p_mean, p_std = yp.mean(1), yp.std(1)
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
# MAIN PIPELINE
# ============================================================================
def run_pipeline(folder_path, selected_channels, output_dir):
    """
    PLS Total decoder — single PLSRegression for all primary parameters.
    n_components selected by cross-validated R².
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
        weighted_erds = extract_weighted_erds(eeg_clean, sfreq, [(4,8),(9,11)], [3.25,3.45])
        all_erds      = weighted_erds[..., np.newaxis]
        primary_data, primary_names = extract_primary_kinetic_parameters(kin_data, kin_names)
        preprocessed[mat_file] = dict(participant_id=pid, sfreq=sfreq, kin_sfreq=kin_sfreq,
                                       all_erds_features=all_erds,
                                       primary_data=primary_data, primary_names=primary_names)
        print(f"  ✓ P{pid}: {primary_data.shape[1]} params [{', '.join(primary_names)}]")

    if not preprocessed: print("Nothing preprocessed. Exiting."); return
    pid_to_files = defaultdict(list)
    for mf, pp in preprocessed.items():
        pid_to_files[pp['participant_id']].append(mf)

    def _build_XY(pp):
        e = pp['all_erds_features']; y = pp['primary_data']
        n = min(e.shape[1], y.shape[0])
        return e[:, :n, :].transpose(1,0,2).reshape(n,-1), y[:n,:]

    def _evaluate_pls(pls, x_sc, y_sc, X_te, y_te, pnames, sfreq_val, pid, prefix):
        chunk_size = 100
        preds      = []
        po         = PseudoOnlineBatchIterator(X_te, chunk_size=chunk_size, participant_id=pid)
        t0         = time.time()
        for _, chunk in po:
            X_sc = x_sc.transform(chunk)
            raw  = pls.predict(X_sc)
            preds.append(y_sc.inverse_transform(raw))
        print(f"  Prediction: {po.n_batches} chunks in {time.time()-t0:.2f}s")

        y_pred = sanitize_array(np.concatenate(preds))
        y_true = sanitize_array(y_te[:y_pred.shape[0]])
        n_min  = min(y_pred.shape[0], y_true.shape[0])
        y_pred, y_true = y_pred[:n_min], y_true[:n_min]
        lat    = np.array(po.latencies)
        mean_ms = lat.mean()*1000; rtf = lat.mean()/(chunk_size/sfreq_val)
        print(f"  Latency: mean={mean_ms:.2f} ms  RTF={rtf:.4f}")

        m_df                = calculate_metrics(y_true, y_pred, pnames)
        m_df['Participant'] = f'P{pid}'
        m_df                = m_df[['Participant','Parameter','MSE','R2','MAE']]
        for i, pname in enumerate(pnames):
            plot_average_trajectory_per_parameter(y_true[:,i], y_pred[:,i], pname, output_dir, f'{prefix}_{pid}')
            plot_scatter_per_parameter(y_true[:,i], y_pred[:,i], pname, output_dir, f'{prefix}_{pid}')
            plot_windowed_trajectory(y_true[:,i], y_pred[:,i], pname, output_dir, f'{prefix}_{pid}', sfreq=sfreq_val)
        t_df  = perform_paired_ttest(y_true, y_pred, pnames, pid)
        l_df  = pd.DataFrame({'Participant': f'P{pid}', 'Chunk': np.arange(len(lat)), 'Latency_ms': lat*1000})
        ls_df = pd.DataFrame({'Participant':[f'P{pid}'],'Mean_ms':[mean_ms],'Std_ms':[lat.std()*1000],
                              'Min_ms':[lat.min()*1000],'Max_ms':[lat.max()*1000],'RTF':[rtf]})
        return m_df, t_df, l_df, ls_df

    ss_metrics, ss_ttests, ss_lat, ss_lat_sum = [], [], [], []
    si_metrics, si_ttests, si_lat, si_lat_sum = [], [], [], []
    ss_pls_configs = []

    # ── PHASE 1: SUBJECT-SPECIFIC ────────────────────────────────────────────
    print(f"\n{'='*80}\nPHASE 1: SUBJECT-SPECIFIC (PLS Total)\n{'='*80}")
    for pid in sorted(pid_to_files):
        X_list, y_list = [], []; sfreq_pid = None
        for mf in pid_to_files[pid]:
            X, y = _build_XY(preprocessed[mf]); X_list.append(X); y_list.append(y)
            if sfreq_pid is None: sfreq_pid = preprocessed[mf]['sfreq']
        X_all = np.concatenate(X_list); y_all = np.concatenate(y_list)
        pnames = preprocessed[pid_to_files[pid][0]]['primary_names']

        X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=0.2, random_state=42)
        X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.15, random_state=42)
        print(f"\n  P{pid}: Train={X_tr.shape[0]}  Val={X_va.shape[0]}  Test={X_te.shape[0]}")

        # Scale X and y
        x_sc = StandardScaler().fit(X_tr); y_sc = StandardScaler().fit(y_tr)
        X_tr_s = x_sc.transform(X_tr); y_tr_s = y_sc.transform(y_tr)

        # Tune n_components (PLS doesn't need a val set — CV on train fold)
        pls, best_nc, best_r2 = tune_pls_n_components(X_tr_s, y_tr_s)
        ss_pls_configs.append({'Participant': f'P{pid}', 'n_components': best_nc, 'CV_R2': best_r2})

        m, t, l, ls = _evaluate_pls(pls, x_sc, y_sc, X_te, y_te, pnames, sfreq_pid, pid, 'SS')
        ss_metrics.append(m); ss_ttests.append(t); ss_lat.append(l); ss_lat_sum.append(ls)
        print(m.to_string(index=False))

    # ── PHASE 2: SUBJECT-INDEPENDENT ─────────────────────────────────────────
    print(f"\n{'='*80}\nPHASE 2: SUBJECT-INDEPENDENT (PLS Total)\n{'='*80}")
    part_splits  = {}; X_gtr, y_gtr = [], []; g_pnames = g_sfreq = None
    for pid in sorted(pid_to_files):
        X_list, y_list = [], []; sfreq_pid = None
        for mf in pid_to_files[pid]:
            X, y = _build_XY(preprocessed[mf]); X_list.append(X); y_list.append(y)
            if sfreq_pid is None: sfreq_pid = preprocessed[mf]['sfreq']
        X_all = np.concatenate(X_list); y_all = np.concatenate(y_list)
        pnames = preprocessed[pid_to_files[pid][0]]['primary_names']
        X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=0.2, random_state=42)
        part_splits[pid] = (X_te, y_te, pnames, sfreq_pid)
        X_gtr.append(X_tr); y_gtr.append(y_tr)
        if g_pnames is None: g_pnames = pnames; g_sfreq = sfreq_pid

    if X_gtr:
        X_gtr = np.concatenate(X_gtr); y_gtr = np.concatenate(y_gtr)
        g_x_sc = StandardScaler().fit(X_gtr); g_y_sc = StandardScaler().fit(y_gtr)
        Xgtr_s = g_x_sc.transform(X_gtr); ygtr_s = g_y_sc.transform(y_gtr)
        print(f"  Global pool: {X_gtr.shape[0]} samples")
        si_pls, si_nc, si_r2 = tune_pls_n_components(Xgtr_s, ygtr_s)
        print(f"  SI best n_components={si_nc}  CV R²={si_r2:.4f}")
        for pid in sorted(part_splits):
            X_te, y_te, pnames, sfreq_pid = part_splits[pid]
            print(f"\n  Evaluating SI on P{pid} ({X_te.shape[0]} samples)…")
            m, t, l, ls = _evaluate_pls(si_pls, g_x_sc, g_y_sc, X_te, y_te, pnames, sfreq_pid, pid, 'SI')
            si_metrics.append(m); si_ttests.append(t); si_lat.append(l); si_lat_sum.append(ls)

    # ── PHASE 3: EXCEL ───────────────────────────────────────────────────────
    print(f"\n{'='*80}\nPHASE 3: WRITING EXCEL\n{'='*80}")
    excel_path = output_dir / 'pls_total_results.xlsx'
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        if ss_pls_configs:
            pd.DataFrame(ss_pls_configs).to_excel(writer, sheet_name='SS_PLS_Config', index=False)
        pd.DataFrame({'SI_n_components': [si_nc if si_nc is not None else 'N/A'],
                      'SI_CV_R2':        [si_r2 if si_r2 is not None else 'N/A']})\
          .to_excel(writer, sheet_name='SI_PLS_Config', index=False)
        for tag, metrics, ttests, lat, lat_sum in [
                ('SS', ss_metrics, ss_ttests, ss_lat, ss_lat_sum),
                ('SI', si_metrics, si_ttests, si_lat, si_lat_sum)]:
            if not metrics: continue
            all_m = pd.concat(metrics, ignore_index=True)
            all_m.to_excel(writer, sheet_name=f'{tag}_All_Metrics', index=False)
            all_m.groupby('Parameter')[['MSE','R2','MAE']].mean().reset_index()\
                 .to_excel(writer, sheet_name=f'{tag}_Avg_By_Parameter', index=False)
            pd.DataFrame({'Metric':['MSE','R2','MAE'],
                          'Mean':[all_m[m].mean() for m in ['MSE','R2','MAE']],
                          'Std': [all_m[m].std()  for m in ['MSE','R2','MAE']],
                          'Min': [all_m[m].min()  for m in ['MSE','R2','MAE']],
                          'Max': [all_m[m].max()  for m in ['MSE','R2','MAE']]})\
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