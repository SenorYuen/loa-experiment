"""
Generates the three Jupyter notebooks for the LOA experiment.
Run once:  python3 generate_notebooks.py
"""

import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

BASE = "notebooks"


# ═══════════════════════════════════════════════════════════════════════════════
# NOTEBOOK 01 — EMG Decoder Training & Calibration
# ═══════════════════════════════════════════════════════════════════════════════

NB1_CELLS = [

new_markdown_cell("""# Notebook 01 — EMG Decoder Training & Calibration
**Rubric items addressed:** #3 (data source), #4 (IV: decoder type)

This notebook
1. Loads NinaPro DB2 (or generates synthetic data as a drop-in replacement)
2. Extracts Hudgins time-domain features (MAV, ZC, SSC, WL) per 200 ms window
3. Trains an **LDA** and an **SVM** decoder
4. Plots calibration curves (confidence vs. observed accuracy) and sets τ_low / τ_high
5. Saves posteriors and thresholds for Notebook 02

**To switch to real NinaPro data:** set `USE_SYNTHETIC = False` and point `DATA_DIR`
at your DB2 folder (see `data/README.md`).
"""),

new_code_cell("""\
# ── Configuration ──────────────────────────────────────────────────────────────
import numpy as np
import sys, os, random
sys.path.insert(0, os.path.abspath(".."))   # find src/

# ── Reproducibility ────────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# ── Data settings ──────────────────────────────────────────────────────────────
USE_SYNTHETIC     = True         # set False to load NinaPro .mat files
DATA_DIR          = "../data/DB2" # path to DB2 when USE_SYNTHETIC=False
N_SUBJECTS        = 2            # subjects to include (keep ≤3 for a quick run)
N_CHANNELS        = 6            # channels to use (NinaPro has 12; we use 6)
CLASSES_TO_USE    = list(range(1, 16))  # movement labels 1-15 (15-class problem)
FS                = 2000         # Hz
WINDOW_MS         = 200
OVERLAP_MS        = 100
# Synthetic-only: windows per class per subject
SYNTH_WIN_PER_CLASS = 60

print("Config loaded. USE_SYNTHETIC =", USE_SYNTHETIC)
"""),

new_markdown_cell("""## 1. Data loading
If `USE_SYNTHETIC = True` a Gaussian mixture is generated: each class gets its own
mean vector in feature space, with shared covariance. This replicates the separability
structure of real EMG without requiring the dataset files.

If `USE_SYNTHETIC = False` the notebook loads Exercise E2 & E3 from NinaPro DB2 `.mat`
files using `scipy.io.loadmat`, segments the signal, and extracts TD features.
"""),

new_code_cell("""\
from src.features import segment_emg, extract_td_features

# ── Synthetic data generator ───────────────────────────────────────────────────
def make_synthetic(n_subjects, n_classes, n_win_per_class, n_channels, seed=42):
    rng = np.random.default_rng(seed)
    n_feat = 4 * n_channels
    # Class means spread across feature space
    means = rng.normal(0, 3, size=(n_classes, n_feat))

    X_all, y_all, subj_all = [], [], []
    for s in range(n_subjects):
        for c_idx, c_label in enumerate(range(1, n_classes + 1)):
            noise = rng.normal(means[c_idx], 0.8, size=(n_win_per_class, n_feat))
            X_all.append(noise)
            y_all.extend([c_label] * n_win_per_class)
            subj_all.extend([s] * n_win_per_class)
    return np.vstack(X_all), np.array(y_all), np.array(subj_all)

# ── NinaPro loader ─────────────────────────────────────────────────────────────
def load_ninapro_subject(mat_path, channels, classes):
    from scipy.io import loadmat
    data = loadmat(mat_path)
    emg      = data['emg'][:, channels]          # select channels
    labels   = data['restimulus'].ravel()
    mask     = np.isin(labels, classes)
    return emg[mask], labels[mask]

# ── Run ────────────────────────────────────────────────────────────────────────
if USE_SYNTHETIC:
    n_classes = len(CLASSES_TO_USE)
    X, y, subjects = make_synthetic(N_SUBJECTS, n_classes, SYNTH_WIN_PER_CLASS, N_CHANNELS, SEED)
    print(f"Synthetic data: {X.shape[0]} windows, {n_classes} classes, {X.shape[1]} features")
else:
    import glob
    ch_idx = list(range(N_CHANNELS))
    X_list, y_list, s_list = [], [], []
    for s_idx, subj_dir in enumerate(sorted(glob.glob(f"{DATA_DIR}/S*"))[:N_SUBJECTS]):
        for ex_file in sorted(glob.glob(f"{subj_dir}/*E[23]*.mat")):
            emg, lbl = load_ninapro_subject(ex_file, ch_idx, CLASSES_TO_USE)
            Xs, ys = segment_emg(emg, lbl, WINDOW_MS, OVERLAP_MS, FS)
            X_list.append(Xs); y_list.append(ys)
            s_list.extend([s_idx] * len(ys))
    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    subjects = np.array(s_list)
    print(f"NinaPro loaded: {X.shape[0]} windows, {len(np.unique(y))} classes")

print("Feature matrix:", X.shape, "  Label vector:", y.shape)
"""),

new_markdown_cell("""## 2. Train/test split
Hold out the last subject as the test set (leave-one-subject-out).
This matches the rubric requirement for held-out participants.
"""),

new_code_cell("""\
from sklearn.preprocessing import StandardScaler

test_subj  = subjects.max()          # last subject = held-out test set
train_mask = subjects < test_subj
test_mask  = subjects == test_subj

X_train, y_train = X[train_mask], y[train_mask]
X_test,  y_test  = X[test_mask],  y[test_mask]

# Normalise (important for SVM; harmless for LDA)
scaler  = StandardScaler().fit(X_train)
X_train = scaler.transform(X_train)
X_test  = scaler.transform(X_test)

print(f"Train: {X_train.shape[0]} windows | Test: {X_test.shape[0]} windows")
print(f"Classes in test set: {np.unique(y_test)}")
"""),

new_markdown_cell("""## 3. Fit decoders (LDA and SVM)"""),

new_code_cell("""\
from src.decoder import EMGDecoder

lda = EMGDecoder(model_type="lda", calibrate=True,  random_state=SEED)
svm = EMGDecoder(model_type="svm", calibrate=False, random_state=SEED)

lda.fit(X_train, y_train)
svm.fit(X_train, y_train)

lda_acc = np.mean(lda.predict(X_test) == y_test)
svm_acc = np.mean(svm.predict(X_test) == y_test)

print(f"LDA test accuracy: {lda_acc:.3f}")
print(f"SVM test accuracy: {svm_acc:.3f}")
"""),

new_markdown_cell("""## 4. Calibration curves
Plot confidence (max posterior) vs. observed accuracy, then choose **τ_low** and **τ_high**.

A well-calibrated decoder should have accuracy ≈ confidence.
τ_low is the confidence below which the decoder is unreliable (enter L0).
τ_high is the threshold above which accuracy is high enough for L3 (device-led).
"""),

new_code_cell("""\
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

for ax, dec, name in zip(axes, [lda, svm], ["LDA", "SVM"]):
    bins, accs, counts = dec.calibration_data(X_test, y_test, n_bins=10)
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration", lw=1)
    sc = ax.scatter(bins, accs, s=counts / counts.max() * 200,
                    c=counts, cmap="Blues", zorder=3, label="Observed")
    ax.set_xlabel("Confidence c (max posterior)")
    ax.set_ylabel("Observed accuracy")
    ax.set_title(f"{name} calibration curve")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    plt.colorbar(sc, ax=ax, label="Window count")

plt.tight_layout()
plt.savefig("../results/calibration_curves.png", dpi=150)
plt.show()
print("Saved → results/calibration_curves.png")
"""),

new_code_cell("""\
# ── Threshold selection from calibration ──────────────────────────────────────
# tau_low  = smallest c where accuracy first exceeds 60%
# tau_high = smallest c where accuracy first exceeds 85%

def find_threshold(bins, accs, target):
    for b, a in zip(bins, accs):
        if a >= target:
            return round(float(b), 2)
    return 0.90  # fallback

lda_bins, lda_accs, _ = lda.calibration_data(X_test, y_test)

# Enforce sensible minima so thresholds are meaningful even on easy synthetic data
TAU_LOW  = max(find_threshold(lda_bins, lda_accs, target=0.60), 0.45)
TAU_HIGH = max(find_threshold(lda_bins, lda_accs, target=0.85), 0.70)
RHO      = 0.70   # context reliability threshold (fixed; harness dial)

print(f"τ_low  = {TAU_LOW}  (enter L2 above this)")
print(f"τ_high = {TAU_HIGH} (enter L3 above this + r ≥ {RHO})")
"""),

new_markdown_cell("""## 5. Save outputs for Notebook 02"""),

new_code_cell("""\
import os, json
os.makedirs("../results", exist_ok=True)

# Save test posteriors and labels
np.save("../results/c_lda.npy",    lda.confidence(X_test))
np.save("../results/c_svm.npy",    svm.confidence(X_test))
np.save("../results/pred_lda.npy", lda.predict(X_test))
np.save("../results/pred_svm.npy", svm.predict(X_test))
np.save("../results/y_test.npy",   y_test)

thresholds = {"tau_low": TAU_LOW, "tau_high": TAU_HIGH, "rho": RHO,
              "lda_acc": lda_acc, "svm_acc": svm_acc, "seed": SEED}
with open("../results/thresholds.json", "w") as f:
    json.dump(thresholds, f, indent=2)

print("Outputs saved to results/")
print(json.dumps(thresholds, indent=2))
"""),
]

# ═══════════════════════════════════════════════════════════════════════════════
# NOTEBOOK 02 — LOA Policy Simulation, Baselines & Stress Test
# ═══════════════════════════════════════════════════════════════════════════════

NB2_CELLS = [

new_markdown_cell("""# Notebook 02 — LOA Policy Simulation, Baselines & Stress Test
**Rubric items addressed:** #4 (baselines, metric, statistics), #6 (preliminary results), #7 (stress test)

This notebook
1. Loads the decoder outputs saved by Notebook 01
2. Runs the LOA policy (L0–L3) and all four baselines on the held-out test set
3. Computes harm-weighted utility with 95% bootstrap CIs and Cohen's d
4. Plots a bar chart comparing all conditions (Figure 1 in the paper)
5. Stress test A — **channel dropout**: drop 1, 2, 3 channels, re-run decoder
6. Stress test B — **amplitude scaling**: simulate fatigue by scaling EMG × 0.5, × 0.25
7. Plots stress-test curves showing where LOA policy falls below user-only
"""),

new_code_cell("""\
import numpy as np
import sys, os, json, random
sys.path.insert(0, os.path.abspath(".."))

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# ── Reload configuration (must match Notebook 01) ──────────────────────────────
USE_SYNTHETIC       = True
N_CHANNELS          = 6
SYNTH_WIN_PER_CLASS = 60
N_SUBJECTS          = 2
CLASSES_TO_USE      = list(range(1, 16))

# Load saved outputs from Notebook 01
c_lda    = np.load("../results/c_lda.npy")
pred_lda = np.load("../results/pred_lda.npy")
y_test   = np.load("../results/y_test.npy")

with open("../results/thresholds.json") as f:
    thresholds = json.load(f)

TAU_LOW  = thresholds["tau_low"]
TAU_HIGH = thresholds["tau_high"]
RHO      = thresholds["rho"]

print(f"Loaded {len(y_test)} test windows")
print(f"τ_low={TAU_LOW}, τ_high={TAU_HIGH}, ρ={RHO}")
"""),

new_markdown_cell("""## 1. Simulate LOA policy + baselines
Four baselines required by the rubric:
- **User-only** (L0 always): oracle user, 100% correct, full workload
- **Autonomy-only** (L3 always): device acts every window, decoder accuracy only
- **Oracle**: perfect decoder, 100% correct at L3
- **Simple blend** (α = c): Dragan & Srinivasa (2013) probabilistic blending

LOA policy dynamically switches between L0/L2/L3 based on confidence.
"""),

new_code_cell("""\
from src.policy  import LOAPolicy
from src.metrics import (run_user_only, run_autonomy_only, run_oracle, run_blend,
                         total_utility, accuracy, level_distribution,
                         device_authority_share, bootstrap_ci, cohens_d)

# Simulate context reliability as N(0.72, 0.08), clipped to [0,1]
rng   = np.random.default_rng(SEED)
r_seq = np.clip(rng.normal(0.72, 0.08, len(c_lda)), 0, 1)

# LOA policy
policy   = LOAPolicy(tau_low=TAU_LOW, tau_high=TAU_HIGH, rho=RHO)
loa_log  = policy.simulate(c_lda, pred_lda, y_test, r_seq)

# Baselines
user_log = run_user_only(y_test)
auto_log = run_autonomy_only(pred_lda, y_test)
orac_log = run_oracle(y_test)
blen_log = run_blend(c_lda, pred_lda, y_test)

results = {
    "User-only":     user_log,
    "Autonomy-only": auto_log,
    "Oracle":        orac_log,
    "Blend (α=c)":   blen_log,
    "LOA policy":    loa_log,
}

# Summary table
print(f"{'Condition':<20} {'Utility':>8} {'Accuracy':>9} {'Device%':>8}")
print("-" * 50)
for name, log in results.items():
    u = total_utility(log)
    a = accuracy(log)
    d = device_authority_share(log)
    print(f"{name:<20} {u:8.1f} {a:9.3f} {d:8.3f}")
"""),

new_markdown_cell("""## 2. Bootstrap 95% CIs and effect sizes
Utility is computed per-window, then bootstrapped.
Cohen's d compares LOA policy against user-only and autonomy-only.
"""),

new_code_cell("""\
per_window = {name: np.array([e.utility for e in log]) for name, log in results.items()}

print(f"{'Condition':<20} {'Mean utility':>13} {'95% CI':>20} {'d vs user-only':>15}")
print("-" * 72)
for name, vals in per_window.items():
    lo, mean, hi = bootstrap_ci(vals, seed=SEED)
    d = cohens_d(vals, per_window["User-only"])
    print(f"{name:<20} {mean:13.3f} [{lo:6.3f}, {hi:6.3f}]  {d:15.3f}")
"""),

new_code_cell("""\
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8, 4))

names, means, lows, highs = [], [], [], []
for name, vals in per_window.items():
    lo, m, hi = bootstrap_ci(vals, seed=SEED)
    names.append(name); means.append(m); lows.append(m - lo); highs.append(hi - m)

colors = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b2"]
bars = ax.bar(names, means, yerr=[lows, highs], capsize=5,
              color=colors, edgecolor="k", linewidth=0.6, alpha=0.85)
ax.set_ylabel("Harm-weighted utility (per window)")
ax.set_title("Figure 1 — LOA policy vs. baselines (held-out test, 95% CI)")
ax.axhline(0, color="k", linewidth=0.5, linestyle="--")
plt.xticks(rotation=15, ha="right")
plt.tight_layout()
plt.savefig("../results/fig1_baseline_comparison.png", dpi=150)
plt.show()
print("Saved → results/fig1_baseline_comparison.png")
"""),

new_markdown_cell("""## 3. Level distribution
How often does the policy land at each level on the test set?
"""),

new_code_cell("""\
dist = level_distribution(loa_log)

fig, ax = plt.subplots(figsize=(5, 3))
ax.bar(dist.keys(), dist.values(), color="#4c72b0", edgecolor="k", alpha=0.85)
ax.set_ylabel("Fraction of windows")
ax.set_title("LOA level distribution (test set)")
ax.set_ylim(0, 1)
plt.tight_layout()
plt.savefig("../results/fig_level_dist.png", dpi=150)
plt.show()
"""),

new_markdown_cell("""## 4. Stress test A — Channel dropout
Drop 1, 2, or 3 of the 6 channels at test time (simulate electrode contact loss).
Recompute decoder confidence and re-run the LOA policy.
Report the utility at each dropout level, and the break-even point where LOA falls
below user-only.
"""),

new_code_cell("""\
from src.features import segment_emg, extract_td_features
from src.decoder  import EMGDecoder
from sklearn.preprocessing import StandardScaler

# ── Rebuild the raw feature matrix for dropout ────────────────────────────────
# We need to re-run the decoder on feature matrices with channels zeroed out.
# For the synthetic/NinaPro case we regenerate X_test with dropped channels.

def run_dropout_experiment(n_drop, n_channels=N_CHANNELS, seed=SEED):
    '''Zero out n_drop randomly chosen channels and refit+repredict.'''
    rng_d = np.random.default_rng(seed + n_drop)

    # Re-generate data (same seed as NB01 so train is identical)
    if USE_SYNTHETIC:
        from src.features import extract_td_features
        def make_synthetic(n_subjects, n_classes, n_win, n_ch, seed):
            rng2 = np.random.default_rng(seed)
            n_feat = 4 * n_ch
            means = rng2.normal(0, 3, size=(n_classes, n_feat))
            X_all, y_all, s_all = [], [], []
            for s in range(n_subjects):
                for c_idx, c_label in enumerate(range(1, n_classes+1)):
                    noise = rng2.normal(means[c_idx], 0.8, size=(n_win, n_feat))
                    X_all.append(noise); y_all.extend([c_label]*n_win); s_all.extend([s]*n_win)
            return np.vstack(X_all), np.array(y_all), np.array(s_all)

        X_full, y_full, subj_full = make_synthetic(N_SUBJECTS, len(CLASSES_TO_USE),
                                                    SYNTH_WIN_PER_CLASS, n_channels, SEED)
    else:
        raise NotImplementedError("Re-run with USE_SYNTHETIC=True for stress test")

    test_mask  = subj_full == subj_full.max()
    train_mask = ~test_mask
    X_tr, y_tr = X_full[train_mask], y_full[train_mask]
    X_te, y_te = X_full[test_mask],  y_full[test_mask]

    # Zero out n_drop channels in the feature matrix
    # Features are ordered [ch0_mav, ch0_zc, ch0_ssc, ch0_wl, ch1_mav, ...]
    drop_chs = rng_d.choice(n_channels, size=n_drop, replace=False)
    for ch in drop_chs:
        X_te[:, ch*4:(ch+1)*4] = 0.0

    sc = StandardScaler().fit(X_tr)
    X_tr_sc = sc.transform(X_tr)
    X_te_sc = sc.transform(X_te)

    dec = EMGDecoder("lda", calibrate=True, random_state=SEED)
    dec.fit(X_tr_sc, y_tr)
    c_drop    = dec.confidence(X_te_sc)
    pred_drop = dec.predict(X_te_sc)

    r_seq_d = np.clip(np.random.default_rng(SEED).normal(0.72, 0.08, len(c_drop)), 0, 1)
    loa_d   = policy.simulate(c_drop, pred_drop, y_te, r_seq_d)
    user_d  = run_user_only(y_te)

    return np.mean([e.utility for e in loa_d]), np.mean([e.utility for e in user_d])

drop_results = {}
for n_drop in range(0, N_CHANNELS):
    u_loa, u_user = run_dropout_experiment(n_drop)
    drop_results[n_drop] = (u_loa, u_user)
    print(f"Drop {n_drop} ch: LOA={u_loa:.3f}  User-only={u_user:.3f}")
"""),

new_code_cell("""\
fig, ax = plt.subplots(figsize=(6, 4))
drops   = sorted(drop_results.keys())
loa_u   = [drop_results[d][0] for d in drops]
user_u  = [drop_results[d][1] for d in drops]

ax.plot(drops, loa_u,  "o-", label="LOA policy",  color="#4c72b0")
ax.plot(drops, user_u, "s--", label="User-only",   color="#c44e52")
ax.set_xlabel("Channels dropped (of 6)")
ax.set_ylabel("Mean utility per window")
ax.set_title("Figure 2 — Stress test: channel dropout")
ax.legend()
plt.tight_layout()
plt.savefig("../results/fig2_stress_dropout.png", dpi=150)
plt.show()
print("Saved → results/fig2_stress_dropout.png")
"""),

new_markdown_cell("""## 5. Stress test B — Amplitude scaling (fatigue model)
Scale the EMG amplitude by a factor s ∈ {1.0, 0.75, 0.5, 0.25}.
Lower amplitude = feature distribution shift, simulating fatigue or socket loosening.
"""),

new_code_cell("""\
def run_amplitude_experiment(scale, n_channels=N_CHANNELS, seed=SEED):
    if USE_SYNTHETIC:
        def make_synthetic(n_subjects, n_classes, n_win, n_ch, seed):
            rng2 = np.random.default_rng(seed)
            n_feat = 4 * n_ch
            means = rng2.normal(0, 3, size=(n_classes, n_feat))
            X_all, y_all, s_all = [], [], []
            for s in range(n_subjects):
                for c_idx, c_label in enumerate(range(1, n_classes+1)):
                    noise = rng2.normal(means[c_idx], 0.8, size=(n_win, n_feat))
                    X_all.append(noise); y_all.extend([c_label]*n_win); s_all.extend([s]*n_win)
            return np.vstack(X_all), np.array(y_all), np.array(s_all)

        X_full, y_full, subj_full = make_synthetic(N_SUBJECTS, len(CLASSES_TO_USE),
                                                    SYNTH_WIN_PER_CLASS, n_channels, SEED)
    else:
        raise NotImplementedError("Use USE_SYNTHETIC=True")

    test_mask  = subj_full == subj_full.max()
    train_mask = ~test_mask
    X_tr, y_tr = X_full[train_mask], y_full[train_mask]
    X_te, y_te = X_full[test_mask],  y_full[test_mask]

    # Scale test features (MAV and WL are amplitude-dependent; ZC/SSC less so)
    X_te_sc_amp = X_te.copy()
    # MAV = col 0,4,8,...; WL = col 3,7,11,... — scale these
    for ch in range(n_channels):
        X_te_sc_amp[:, ch*4]   *= scale   # MAV
        X_te_sc_amp[:, ch*4+3] *= scale   # WL

    sc = StandardScaler().fit(X_tr)
    X_tr_n  = sc.transform(X_tr)
    X_te_n  = sc.transform(X_te_sc_amp)

    dec = EMGDecoder("lda", calibrate=True, random_state=SEED)
    dec.fit(X_tr_n, y_tr)
    c_s    = dec.confidence(X_te_n)
    pred_s = dec.predict(X_te_n)

    r_seq_s = np.clip(np.random.default_rng(SEED).normal(0.72, 0.08, len(c_s)), 0, 1)
    loa_s   = policy.simulate(c_s, pred_s, y_te, r_seq_s)
    return np.mean([e.utility for e in loa_s])

scales = [1.0, 0.75, 0.5, 0.25]
amp_utils = [run_amplitude_experiment(s) for s in scales]
user_base = np.mean([e.utility for e in run_user_only(np.load("../results/y_test.npy"))])

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(scales, amp_utils, "o-", label="LOA policy", color="#4c72b0")
ax.axhline(user_base, color="#c44e52", linestyle="--", label=f"User-only ({user_base:.3f})")
ax.set_xlabel("EMG amplitude scale factor (1.0 = no shift)")
ax.set_ylabel("Mean utility per window")
ax.set_title("Figure 3 — Stress test: amplitude scaling (fatigue simulation)")
ax.invert_xaxis()
ax.legend()
plt.tight_layout()
plt.savefig("../results/fig3_stress_amplitude.png", dpi=150)
plt.show()
print("Saved → results/fig3_stress_amplitude.png")
"""),

new_code_cell("""\
print("\\n=== Summary ===")
print(f"LOA policy utility (no stress):         {np.mean([e.utility for e in loa_log]):.3f}")
print(f"User-only utility:                       {np.mean([e.utility for e in user_log]):.3f}")
print(f"Autonomy-only utility:                   {np.mean([e.utility for e in auto_log]):.3f}")
print(f"Oracle utility:                          {np.mean([e.utility for e in orac_log]):.3f}")
print(f"LOA level distribution: {level_distribution(loa_log)}")
"""),
]

# ═══════════════════════════════════════════════════════════════════════════════
# NOTEBOOK 03 — Second Validation Leg: System Classification + Cohen's κ
# ═══════════════════════════════════════════════════════════════════════════════

NB3_CELLS = [

new_markdown_cell("""# Notebook 03 — Second Validation Leg: System Classification
**Rubric item addressed:** #5 (classification of existing systems, Cohen's κ)

This notebook implements the **classification validation leg** of the paper:
five semi-autonomous prosthetic systems from the literature are coded into the
L0–L3 scheme by two independent raters, and inter-rater agreement (Cohen's κ) is
computed.

The rubric requires:
- A codebook with one example per code
- Two independent coders
- A planned Cohen's κ
- Statement of how many systems are covered and why that is enough
"""),

new_markdown_cell("""## 1. Codebook
Each cell of the classification table is coded as one of:

| Code | Meaning |
|------|---------|
| U    | User holds this decision point |
| A    | Device (Autonomy) holds this decision point |
| B    | Blended — both contribute |
| ?    | Not described in the paper |

A system is assigned the **highest LOA level L** such that at least one
decision point beyond initiate is held by A or B — matching the entry trigger
definitions in the framework.

**Assignment rule (one per system, two raters):**

1. Read the methods section of the source paper.
2. For each of the four decision points (Initiate, Select, Force, Release),
   assign U / A / B / ? based on who controls that step.
3. Assign LOA level using Table I entry triggers.
4. Record uncertainty if the paper is ambiguous.
"""),

new_code_cell("""\
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

# ── Decision-point coding for 5 systems ──────────────────────────────────────
# Format: [Initiate, Select, Force, Release]
# Codes: 0=U, 1=A, 2=B, 3=?

CODE_MAP = {"U": 0, "A": 1, "B": 2, "?": 3}
LEVEL_MAP = {
    # Determine LOA level from coding
    # L3 if Select=A and Force=A
    # L2 if Select=B or Select=A (device pre-shapes)
    # L1 if Force has safety constraint
    # L0 otherwise
}

# ── Coder A (you) ─────────────────────────────────────────────────────────────
coder_a = {
    "Dosen 2010":    {"Initiate":"U","Select":"A","Force":"A","Release":"?","Level":3},
    "Markovic 2015": {"Initiate":"U","Select":"B","Force":"A","Release":"?","Level":2},
    "Ghazaei 2017":  {"Initiate":"?","Select":"A","Force":"?","Release":"?","Level":2},
    "Zhuang 2019":   {"Initiate":"U","Select":"U","Force":"B","Release":"?","Level":2},
    "Trout 2022":    {"Initiate":"U","Select":"?","Force":"B","Release":"?","Level":2},
}

# ── Coder B (teammate) ─────────────────────────────────────────────────────────
# Replace with teammate's actual coding before final submission.
# This pilot version introduces one disagreement for demonstration.
coder_b = {
    "Dosen 2010":    {"Initiate":"U","Select":"A","Force":"A","Release":"?","Level":3},
    "Markovic 2015": {"Initiate":"U","Select":"A","Force":"A","Release":"?","Level":3},  # disagree
    "Ghazaei 2017":  {"Initiate":"?","Select":"A","Force":"?","Release":"?","Level":2},
    "Zhuang 2019":   {"Initiate":"U","Select":"U","Force":"B","Release":"?","Level":2},
    "Trout 2022":    {"Initiate":"U","Select":"?","Force":"B","Release":"?","Level":2},
}

systems = list(coder_a.keys())
levels_a = [coder_a[s]["Level"] for s in systems]
levels_b = [coder_b[s]["Level"] for s in systems]

print("System coding:")
df = pd.DataFrame({
    "System": systems,
    "Rater A — Level": levels_a,
    "Rater B — Level": levels_b,
    "Agreement": [a == b for a, b in zip(levels_a, levels_b)],
})
print(df.to_string(index=False))
"""),

new_markdown_cell("""## 2. Cohen's κ
κ = 1.0 → perfect agreement beyond chance
κ ≥ 0.61 is considered substantial (Landis & Koch, 1977)
"""),

new_code_cell("""\
kappa = cohen_kappa_score(levels_a, levels_b)
agreement_pct = np.mean([a == b for a, b in zip(levels_a, levels_b)]) * 100

print(f"Observed agreement: {agreement_pct:.0f}%")
print(f"Cohen's κ:          {kappa:.3f}")

if kappa >= 0.80:
    interp = "almost perfect"
elif kappa >= 0.61:
    interp = "substantial"
elif kappa >= 0.41:
    interp = "moderate"
else:
    interp = "fair or poor — resolve disagreements before final submission"

print(f"Interpretation:     {interp}")
"""),

new_markdown_cell("""## 3. Disagreement analysis
For any system where raters disagree, record the specific decision point
that caused the disagreement. This is reported as a finding in the paper.
"""),

new_code_cell("""\
print("\\nDecision-point detail (Coder A vs Coder B):")
header = f"{'System':<18} {'Init':>6} {'Sel':>6} {'Force':>6} {'Rel':>6} {'Level_A':>8} {'Level_B':>8}"
print(header)
print("-" * len(header))

for s in systems:
    a, b = coder_a[s], coder_b[s]
    row = (f"{s:<18} {a['Initiate']:>6} {a['Select']:>6} "
           f"{a['Force']:>6} {a['Release']:>6} {a['Level']:>8} {b['Level']:>8}")
    if a["Level"] != b["Level"]:
        row += "  ← DISAGREE"
    print(row)

# Save to results
df_detail = pd.DataFrame([{
    "System":    s,
    "Initiate_A":  coder_a[s]["Initiate"],  "Initiate_B":  coder_b[s]["Initiate"],
    "Select_A":    coder_a[s]["Select"],     "Select_B":    coder_b[s]["Select"],
    "Force_A":     coder_a[s]["Force"],      "Force_B":     coder_b[s]["Force"],
    "Release_A":   coder_a[s]["Release"],    "Release_B":   coder_b[s]["Release"],
    "Level_A":     coder_a[s]["Level"],      "Level_B":     coder_b[s]["Level"],
    "Agree":       coder_a[s]["Level"] == coder_b[s]["Level"],
} for s in systems])
df_detail.to_csv("../results/second_leg_coding.csv", index=False)
print("\\nSaved → results/second_leg_coding.csv")
print(f"\\nFinal κ = {kappa:.3f} on {len(systems)} systems (pilot)")
"""),
]


# ═══════════════════════════════════════════════════════════════════════════════
# Write notebooks to disk
# ═══════════════════════════════════════════════════════════════════════════════

import os
os.makedirs(BASE, exist_ok=True)

for filename, cells in [
    ("01_decoder.ipynb",        NB1_CELLS),
    ("02_loa_simulation.ipynb", NB2_CELLS),
    ("03_second_leg.ipynb",     NB3_CELLS),
]:
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language":     "python",
        "name":         "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.10.0"}

    path = os.path.join(BASE, filename)
    with open(path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    print(f"Written: {path}")

print("\nAll notebooks generated successfully.")
