# LOA Experiment — Shared Autonomy in Upper-Limb Prosthetics
**BMEN 519 · Fall 2026 · Interim submission**

Validates the four-level shared-autonomy framework (L0–L3) proposed in the paper
using NinaPro EMG data and a policy simulation harness.

---

## Repository layout
    
```
loa-experiment/
├── README.md               ← this file
├── requirements.txt        ← pip dependencies (or use uv)
├── pyproject.toml          ← uv configuration
├── uv.lock                 ← uv lock file (auto-generated)
├── run_experiment.py       ← MAIN: full three-dataset pipeline (DB2+DB3+DB6)
├── generate_notebooks.py   ← optional: regenerate the proof-of-concept notebooks
├── src/
│   ├── features.py         ← Hudgins TD feature extraction
│   ├── decoder.py          ← LDA / SVM with calibrated posteriors
│   ├── policy.py           ← LOA policy (L0–L3) + window-level log
│   ├── metrics.py          ← baselines, utility, bootstrap CIs, Cohen's d
│   ├── plots.py            ← confusion matrices, calibration curves, dot plots
│   ├── calibration.py      ← threshold selection, ECE
│   └── data_loader.py      ← NinaPro zip extraction, .mat loading, feature windowing
├── notebooks/
│   ├── 01_decoder.ipynb    ← (optional) proof-of-concept: decoder on DB2 only
│   ├── 02_loa_simulation.ipynb ← (optional) proof-of-concept: LOA policy on DB2 only
│   └── 03_second_leg.ipynb ← (optional) proof-of-concept: system classification
├── data/
│   ├── README.md           ← NinaPro download instructions
│   ├── DB2/                ← place extracted DB2_s1.zip, DB2_s2.zip, ... here
│   ├── DB3/                ← place extracted DB3_s1.zip, DB3_s2.zip, ... here
│   └── DB6/                ← place extracted DB6_s1.zip, DB6_s2.zip, ... here
└── results/                ← auto-created; holds outputs from run_experiment.py
```

---

## Two workflows: Full experiment vs. Quick proof-of-concept

This repository supports two different use cases:

### **1. FULL EXPERIMENT (recommended for the paper)**

Runs the complete three-dataset pipeline: trains on DB2 (intact-limb), tests generalization on DB3 (amputees), and runs stress tests on DB6 (electrode drift). This is the **primary experiment**.

**Command (using `uv`):**
```bash
uv sync
uv run python run_experiment.py --data-dir data --out-dir results/real
```

**Command (using `pip`):**
```bash
pip install -r requirements.txt
python3 run_experiment.py --data-dir data --out-dir results/real
```

**What it does:**
1. Loads DB2 (40 subjects), DB3 (11 subjects), DB6 (10 subjects) by default
2. **DB2 primary experiment:** Trains LDA and SVM decoders using per-participant repetitions (reps 1,3,4 train / rep 6 calibrate / reps 2,5 test)
3. Sets τ_low and τ_high thresholds on DB2 calibration data (from accuracy targets: 70% and 85%)
4. Evaluates LOA policy + 4 baselines on DB2 test data
5. **DB3 transfer test:** Runs DB2 model and thresholds on all DB3 windows (do thresholds generalize to amputees?)
6. **DB6 stress test:** Trains separate decoder on DB6, tests over 5 days (simulates electrode drift and fatigue)
7. Generates confusion matrices, calibration curves, per-participant utility dot plots, stress test curves, results tables

Subject counts can be adjusted with `--n-db2-subjects`, `--n-db3-subjects`,
and `--n-db6-subjects`. The legacy `--n-subjects` option overrides all three.
The run summary records the subject IDs actually loaded for each dataset.

**Output structure:**
```
results/real/<UTC timestamp>/
├── lda/                                     ← results for LDA decoder
│   ├── DB2_01_confusion.png                 ← DB2 test confusion matrix
│   ├── DB2_04_calibration_curve.png         ← where τ_low, τ_high are set
│   ├── LDA_DB2_test_13_participant_utility_dots.png  ← per-participant utility
│   ├── STRESS_A_dropout.png                 ← LOA vs user-only as channels drop
│   ├── STRESS_B_amplitude.png               ← LOA vs user-only as fatigue simulated
│   ├── DB3_transfer_01_confusion.png        ← DB3 on DB2 model/thresholds
│   ├── LDA_DB3_transfer_13_participant_utility_dots.png
│   ├── DB6_01_confusion.png                 ← DB6 day 2–5 combined
│   ├── LDA_DB6_day2_13_participant_utility_dots.png  ← one plot per day
│   ├── LDA_DB6_day3_13_participant_utility_dots.png
│   ├── LDA_DB6_day4_13_participant_utility_dots.png
│   ├── LDA_DB6_day5_13_participant_utility_dots.png
│   ├── results_table.csv                    ← one row per condition (accuracy, LOA distribution)
│   ├── utility_table.csv                    ← per-participant utility CI and effect sizes
│   └── thresholds.json                      ← τ_low, τ_high, ρ used
└── svm/                                     ← identical structure for SVM decoder
```
Each pipeline invocation creates a new UTC-timestamped directory under `--out-dir`,
preserving previous runs instead of overwriting them.

**Prerequisites:**
- Download NinaPro DB2, DB3, DB6 from https://ninapro.hevs.ch/ (requires free registration)
- Extract all three to `data/DB2/`, `data/DB3/`, `data/DB6/` (see `data/README.md` for details)
- Full run takes ~10–30 min depending on hardware

---

### **2. QUICK PROOF-OF-CONCEPT (optional, for rapid iteration)**

Runs three standalone Jupyter notebooks with synthetic data (no downloads required). Useful for testing code changes or understanding the pipeline without committing to a 30-minute run on real data.

**Command (using `uv`):**
```bash
uv sync
uv run python generate_notebooks.py   # regenerate notebooks if needed
uv run jupyter notebook notebooks/01_decoder.ipynb
```

**Command (using `pip`):**
```bash
pip install -r requirements.txt
python3 generate_notebooks.py
jupyter notebook notebooks/01_decoder.ipynb
```

**What it does:**
1. Generates synthetic EMG data: Gaussian mixture model, 2 subjects, 3 classes, 60 windows per class
2. Trains LDA/SVM on half the synthetic data
3. Plots calibration curves and sets thresholds
4. Runs LOA policy + 4 baselines on the other half
5. Computes stress tests (channel dropout, amplitude scaling)

**Run the three notebooks in order:**
1. `01_decoder.ipynb` — data loading, decoder training, calibration curves
2. `02_loa_simulation.ipynb` — LOA policy sim, baseline comparison, stress tests
3. `03_second_leg.ipynb` — system classification, Cohen's κ

**Output:**
```
results/
├── c_lda.npy           ← confidence scores (synthetic)
├── pred_lda.npy        ← predictions (synthetic)
├── y_test.npy          ← true labels (synthetic)
└── thresholds.json     ← synthetic thresholds (not used in paper)
```

**Prerequisites:**
- None — synthetic data is generated on the fly

**To switch a notebook to real DB2 data (single-dataset only):**
```python
USE_SYNTHETIC = False
DATA_DIR      = "../data/DB2"
```
Note: Notebooks only load DB2. For the full three-dataset experiment, use `run_experiment.py` above.

---

## Key differences

| Aspect | Full experiment (`run_experiment.py`) | Quick proof-of-concept (notebooks) |
|--------|---------------------------------------|-----------------------------------|
| **Datasets used** | All three: DB2, DB3, DB6 | DB2 only (each notebook does its own synthetic gen) |
| **Data source** | Real NinaPro (40+11+10 subjects, 100k+ windows) | Synthetic Gaussian mixture (2 subjects, ~1k windows) |
| **Purpose** | Reproduce paper results for submission | Quick iteration, debugging, understanding code |
| **Training** | Per-participant repetition split (prosthesis-realistic) | 50/50 train/test split on synthetic data |
| **Runtime** | 10–30 min | 1–2 min |
| **Validation** | Per-participant bootstrap CIs, Cohen's d, Wilcoxon | Window-level CIs, synthetic-only |
| **Stress tests** | Real DB6 electrode drift over 5 days | Simulated on synthetic data (not real) |
| **Outputs** | 100+ publication-quality PNG figures + CSV tables | Minimal plots + .npy arrays |
| **Reproducibility** | Rubric item #7 (Methods section coverage) | For development only |

---

## Package management: `uv` vs `pip`

This project supports both `uv` (faster) and traditional `pip`:

- **`uv` (recommended):** Fast, deterministic builds. See `pyproject.toml` and `uv.lock`.
  ```bash
  uv sync          # install dependencies
  uv run python run_experiment.py --data-dir data
  ```

- **`pip` (traditional):** Standard Python dependency management.
  ```bash
  pip install -r requirements.txt
  python3 run_experiment.py --data-dir data
  ```

Both approaches install identical packages and produce identical results.

---

## Reproducibility

| Item | Value |
|------|-------|
| Random seed | 42 (set in `run_experiment.py` and all notebooks) |
| Python | 3.10+ |
| Key packages | numpy 1.23+, scikit-learn 1.2+, scipy 1.9+, matplotlib 3.6+, pandas 1.5+, nbformat 5.7+ |
| Feature window | 200 ms (400 samples at 2000 Hz), 100 ms overlap |
| Decoder | LDA with isotonic calibration (CalibratedClassifierCV, cv=3) or SVM (RBF kernel, C=1.0) |
| Thresholds | Fixed at start of evaluation on calibration data; not tuned after results |
| Train/test split (DB2) | Per-participant: reps 1,3,4 train / rep 6 calibrate / reps 2,5 test (prosthesis fitting realistic) |
| Train/test split (DB6) | Day 1 AM train / day 1 PM calibrate / days 2–5 test (electrode drift realistic) |
| DB3 | No retraining — uses DB2 model and thresholds (transfer test) |

---

## Rubric cross-reference (for paper)

| Rubric # | Criterion | Addressed by |
|----------|-----------|--------------|
| 3 | Data source & credibility | `run_experiment.py` loads all three NinaPro DBs with quality checks |
| 4 | Experimental design & IVs | Per-participant split (DB2), transfer (DB3), drift (DB6) |
| 5 | Second validation leg | `notebooks/03_second_leg.ipynb` or `run_experiment.py` outputs second_leg_coding.csv |
| 6 | Preliminary results + stress test | `results_table.csv`, utility dot plots, stress curves (STRESS_A, STRESS_B) |
| 7 | Reproducibility | This README + `thresholds.json` (fixed thresholds logged at run time) |

---

## Citation

If you use this code or data, please cite:

- **NinaPro:** Atzori et al. (2014). "Electromyography data for non-invasive naturally-controlled robotic hand prostheses." *Scientific Data*, 1, 140053. https://doi.org/10.1038/sdata.2014.53
- **Methods:** See this repository's paper draft and Methods section for the LOA framework and experimental design.
