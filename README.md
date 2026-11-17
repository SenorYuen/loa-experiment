# LOA Experiment — Shared Autonomy in Upper-Limb Prosthetics
**BMEN 519 · Fall 2026 · Interim submission**

Validates the four-level shared-autonomy framework (L0–L3) proposed in the paper
using NinaPro EMG data and a policy simulation harness.

---

## Repository layout

```
loa-experiment/
├── README.md               ← this file
├── requirements.txt
├── generate_notebooks.py   ← run once to (re)create the .ipynb files
├── src/
│   ├── features.py         ← Hudgins TD feature extraction
│   ├── decoder.py          ← LDA / SVM with calibrated posteriors
│   ├── policy.py           ← LOA policy (L0–L3) + window-level log
│   └── metrics.py          ← baselines, utility, bootstrap CIs, Cohen's d
├── notebooks/
│   ├── 01_decoder.ipynb    ← data loading, decoder training, calibration curves
│   ├── 02_loa_simulation.ipynb ← policy sim, baseline comparison, stress tests
│   └── 03_second_leg.ipynb ← system classification, Cohen's κ
├── data/
│   └── README.md           ← NinaPro download instructions
└── results/                ← auto-created; holds .npy, .json, .png, .csv outputs
```

---

## Quick start (synthetic data — no download required)

```bash
pip install -r requirements.txt
python3 generate_notebooks.py   # regenerate notebooks if needed
jupyter notebook notebooks/01_decoder.ipynb
```

Run the three notebooks **in order**:
1. `01_decoder.ipynb`        — produces `results/c_lda.npy` and `results/thresholds.json`
2. `02_loa_simulation.ipynb` — requires outputs from NB01; produces Figures 1–3
3. `03_second_leg.ipynb`     — standalone; produces `results/second_leg_coding.csv`

All notebooks default to **`USE_SYNTHETIC = True`** — no data files needed.

---

## Switching to real NinaPro data

1. Register at https://ninapro.hevs.ch/ and download DB2 (and optionally DB3, DB6).
2. Place files under `data/DB2/`, `data/DB3/`, `data/DB6/` (see `data/README.md`).
3. In each notebook, set:
   ```python
   USE_SYNTHETIC = False
   DATA_DIR      = "../data/DB2"
   ```

---

## Reproducing Figure 1

```bash
cd loa-experiment
python3 - << 'EOF'
import subprocess
subprocess.run(["jupyter", "nbconvert", "--to", "notebook",
                "--execute", "notebooks/01_decoder.ipynb",
                "--output",  "notebooks/01_decoder_out.ipynb"])
subprocess.run(["jupyter", "nbconvert", "--to", "notebook",
                "--execute", "notebooks/02_loa_simulation.ipynb",
                "--output",  "notebooks/02_loa_simulation_out.ipynb"])
print("Figure saved to results/fig1_baseline_comparison.png")
EOF
```

---

## Reproducibility

| Item | Value |
|------|-------|
| Random seed | 42 (set in every notebook) |
| Python | 3.10 |
| Key packages | numpy 1.23+, scikit-learn 1.2+, scipy 1.9+ |
| Decoder | LDA with isotonic calibration (CalibratedClassifierCV, cv=3) |
| Feature window | 200 ms, 100 ms overlap, fs = 2000 Hz |
| Test split | Leave-one-subject-out (last subject held out) |

---

## Rubric cross-reference

| Rubric # | Criterion | Notebook |
|----------|-----------|----------|
| 3 | Data source & credibility | NB01 §1 |
| 4 | Experimental design & baselines | NB02 §1–2 |
| 5 | Second validation leg (κ) | NB03 |
| 6 | Preliminary results + stress test | NB02 §4–5 |
| 7 | Reproducibility | This README |
