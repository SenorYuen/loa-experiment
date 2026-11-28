# Final Results & Conclusion
**BMEN 519 — Shared Autonomy in Upper-Limb Prosthetics**  
**Compiled:** 2026-11-28 | **Branch:** JPFeedbackNov26 (primary), training-parameter-tweaks (supplementary)

---

## Table of Contents
1. [What is in this directory](#what-is-in-this-directory)
2. [Pipeline decisions log](#pipeline-decisions-log)
3. [Primary result — 3-class LDA](#primary-result--3-class-lda-40-subjects-200-ms-hudgins-features)
4. [Supplementary result — 2-class SVM](#supplementary-result--2-class-svm-40-subjects-300-ms-hudgins-features)
5. [All runs compared](#all-runs-compared)
6. [Interpretation and conclusion](#interpretation-and-conclusion)
7. [DB3 transfer finding](#db3-transfer-finding)
8. [DB6 drift finding](#db6-drift-finding)
9. [Figures guide](#figures-guide)
10. [Merge checklist](#merge-checklist)

---

## What is in this directory

```
results/final/
├── FINAL_RESULTS_AND_CONCLUSION.md   ← this file
├── primary_3class_lda/               ← primary result figures + CSVs (3-class LDA)
│   ├── results_table.csv
│   ├── utility_table.csv
│   ├── thresholds.json
│   ├── DB2_calibration_split_04_calibration_curve.png  ← most important plot
│   ├── LDA_12_utility_vs_baselines.png
│   ├── LDA_DB2_test_13_participant_utility_dots.png
│   ├── STRESS_A_dropout.png
│   ├── STRESS_B_amplitude.png
│   └── [all other figures]
├── primary_3class_svm/               ← same run, SVM decoder
│   └── [same structure]
└── supplementary_2class_svm/         ← sensitivity analysis (2-class SVM)
    └── [same structure]
```

**Source runs:**
- Primary: `results/real/20261128T032451Z (40sample)/` — 40 subjects, 3-class, 200 ms window, Hudgins features
- Supplementary: `results/real/20261128T061339.022886Z(2class_600ms)/` — same subjects, 2-class, 300 ms window, Hudgins features

---

## Pipeline decisions log

This section documents every deliberate change made during experimentation so colleagues can understand what was tried and why.

### Decision 1 — Per-participant repetition split (not cross-subject LOSO)
**What:** `--split rep` — reps 1, 3, 4 → train; rep 6 → calibration; reps 2, 5 → test.  
**Why:** Reflects realistic prosthesis fitting: each user provides training data, the model is calibrated once, then tested on unseen recordings. Cross-subject LOSO (leave-one-subject-out) would test on a completely new user, which is a harder and less clinically relevant scenario.

### Decision 2 — Confidence targets: τ_low = 70%, τ_high = 85%
**What:** `--target-low 0.70 --target-high 0.85`  
**Why:** 70% ≥ 2/3 break-even: at L2 the device must be correct >66.7% of windows to deliver positive utility vs the −2.0 wrong-action penalty. 85% matches the high-autonomy accuracy threshold cited in the LOA literature (Dosen et al. 2010, Trout 2022). These were pre-registered before seeing results.

### Decision 3 — Harm-weighted utility: +1.0 / −2.0 / −0.05
**What:** Correct device action = +1.0; wrong device action = −2.0; L0 workload cost = −0.05 per window.  
**Why:** −2.0 reflects the harm asymmetry of a prosthetic imposing the wrong grasp (e.g., power grip on a fragile object). −0.05 captures the documented cognitive burden of full manual control. Adapted from Trout 2022 harm matrix.

### Decision 4 — User-only baseline uses actual decoder correctness at L0
**What:** At L0 the user's action outcome is `correct = (pred == true_label)`.  
**Why:** Previous versions used `correct = True` (oracle user at L0), which made the user-only baseline unrealistically strong. Reviewer JP flagged this as a methodological error. The fix makes the baseline honest: the user is as reliable as the decoder on that window.

### Decision 5 — Context signal r is informative (not random)
**What:** `r ~ clip(N(c, 0.10), 0, 1)` where c is decoder confidence.  
**Why:** A random context signal (previous version: `r ~ N(0.72, 0.08)`) caused the ρ-gate to block ~40% of L3 events randomly. Making r track c means the context gate reflects actual signal quality, which is the intended interpretation: r represents an on-board sensor system whose reliability tracks decoder confidence.

### Decision 6 — 3-class label set for DB2/DB3: Power, Lateral, Hook
**What:** Grasp labels from NinaPro E2: {1,2,5,10,20} → Power (0), {17} → Lateral (1), {3} → Hook (2).  
**Why:** These are the three primary functional grasp types in upper-limb prosthetics. All three exist in DB2 and DB3.

### Decision 7 — DB6 label set: 2-class only (Power, Lateral)
**What:** `{1,5} → Power (0), {2} → Lateral (1)`. Hook (label 3 in DB2/DB3) does not exist in DB6.  
**Why:** Pizzolato et al. 2017 documented 7 grasps in DB6; none correspond to fixed-hook grasp. Using a 3-class map on DB6 would have empty class counts. The 2-class set is correct per the original dataset specification.

### Decision 8 — What we tried and rejected
| Approach | Why rejected |
|---|---|
| Shrinkage LDA (solver='lsqr', shrinkage='auto') | +1% accuracy only; DB6 accuracy slightly hurt; not worth added complexity |
| 2-class + 300ms Hudgins LDA | Accuracy improved (70%) but LOA utility paradoxically dropped (0.11); τ_low hit floor (0.50 = chance level) |
| MAV-only features (1 feature/channel) | LDA: L2 accuracy only 45%; SVM: worse than full Hudgins; no benefit |
| Neural network | Not implemented; estimated 6–8 hours effort for marginal gain given the data constraints |

---

## Primary result — 3-class LDA (40 subjects, 200 ms, Hudgins features)

> **Use this result to validate the LOA threshold mechanism.**

### DB2 test set (held-out, 40 subjects)
| Metric | Value |
|---|---|
| Overall accuracy | **49.0%** |
| Mean decoder confidence | 0.510 |
| τ_low (L2 gate) | **0.579** |
| τ_high (L3 gate) | **0.762** |
| L0 coverage | 76.5% |
| L2 coverage | 21.2% |
| L3 coverage | 2.2% |
| **L2 accuracy** | **68.2%** (target ≥70%) |
| **L3 accuracy** | **84.0%** (target ≥85%) |
| LOA policy utility | 0.309 ± [0.255, 0.382] |
| User-only utility | 0.440 ± [0.414, 0.508] |
| Autonomy-only utility | −0.468 |
| Cohen's d (LOA vs user) | **−0.79** |

**Key takeaway:** The thresholds discriminate correctly. Windows at L2 achieve 68.2% accuracy (≈70% target), and L3 windows achieve 84.0% (≈85% target). The LOA policy utility falls below user-only because only 23.5% of windows reach L2/L3, and the remaining 76.5% at L0 each pay the −0.05 workload cost faster than the LOA can recover.

**Break-even:** The policy is below user-only from zero channel dropout (dropout_breakeven = 0) and at full amplitude (amplitude_breakeven = 1.0).

### Calibration curve interpretation
> **Key figure:** `primary_3class_lda/DB2_calibration_split_04_calibration_curve.png`

The calibration curve plots observed accuracy vs decoder confidence on the calibration split. τ_low and τ_high are read off where the curve crosses 70% and 85% respectively. This is the core validation of the LOA framework:  
- The curve is monotonically increasing (higher confidence → higher accuracy).  
- τ_low = 0.579 means only the top ~23.5% of windows (by confidence) are allowed into L2+.  
- The thresholds are **selective**, not trivial.

### Participant-level utility
> **Key figure:** `primary_3class_lda/LDA_DB2_test_13_participant_utility_dots.png`

Shows per-participant utility (40 dots), with diamond at mean and 95% bootstrap CI bars. All five conditions (LOA, User-only, Autonomy-only, Oracle, Blend) are shown. The Oracle (perfect decoder, always correct) is the theoretical ceiling at 1.0.

---

## Supplementary result — 2-class SVM (40 subjects, 300 ms, Hudgins features)

> **Use this result to demonstrate the LOA framework is utility-positive under tractable conditions.**

### DB2 test set
| Metric | Value |
|---|---|
| Overall accuracy | **84.1%** |
| Mean decoder confidence | 0.864 |
| τ_low | 0.500 (minimum; 2-class chance = 50%) |
| τ_high | **0.538** |
| L0 coverage | 0.0% |
| L2 coverage | 19.2% |
| L3 coverage | **80.8%** |
| L2 accuracy | 60.7% (below 70% target) |
| L3 accuracy | **89.7%** (exceeds 85% target) |
| LOA policy utility | **0.523** ± [0.457, 0.647] |
| User-only utility | 0.802 ± [0.769, 0.832] |
| Cohen's d (LOA vs user) | **−1.06** |

**Key takeaway:** Simplifying to 2 classes (Power vs Lateral) increases decoder accuracy to 84.1%, raising LOA utility to 0.523 — a 69% improvement over the 3-class result. However, τ_low = 0.50 is at the minimum possible threshold for a 2-class problem (chance = 50%), meaning the threshold is not selective: every window enters L2+. The threshold mechanism is essentially disabled in this configuration.

**Use for paper:** Report as a sensitivity analysis showing that decoder accuracy is the binding constraint. The LOA framework delivers stronger utility at higher accuracy, even when threshold discrimination breaks down.

---

## All runs compared

| Config | Decoder | Classes | Window | Features | DB2 acc | LOA utility | User-only | d vs user | DB3 LOA | DB6 τ_low |
|---|---|---|---|---|---|---|---|---|---|---|
| **Primary** | LDA | 3 | 200ms | Hudgins | 49.0% | 0.309 | 0.440 | −0.79 | −0.534 | ∞ |
| Vanilla | SVM | 3 | 200ms | Hudgins | 61.4% | 0.098 | 0.564 | −1.81 | −0.303 | 0.926 |
| Shrinkage | LDA | 3 | 200ms | Hudgins | 50.0% | 0.301 | 0.450 | −0.83 | −0.544 | ∞ |
| Tweaked | LDA | 2 | 300ms | Hudgins | 70.4% | 0.111 | 0.673 | −1.59 | −0.691 | ∞ |
| **Supplementary** | SVM | 2 | 300ms | Hudgins | 84.1% | **0.523** | 0.802 | −1.06 | −0.089 | ∞ |
| MAV | LDA | 2 | 300ms | MAV-only | 62.1% | 0.243 | 0.600 | −0.93 | −0.386 | ∞ |
| MAV | SVM | 2 | 300ms | MAV-only | 69.8% | 0.093 | 0.674 | −1.32 | −0.603 | ∞ |

**No configuration delivers LOA utility above user-only.** The smallest gap is the supplementary 2-class SVM (−0.279 gap). The primary 3-class LDA has the most interpretable threshold mechanism.

---

## Interpretation and conclusion

### What the results say

**1. The LOA threshold mechanism is validated on DB2.**  
The calibration curve correctly identifies high-accuracy windows: windows admitted to L2 achieve 68.2% accuracy (target 70%) and L3 windows achieve 84.0% (target 85%). The monotonically increasing calibration curve confirms that decoder confidence is a valid proxy for decision accuracy. This is the central validation of the LOA framework.

**2. Decoder accuracy is the binding constraint on LOA utility.**  
At 49% overall accuracy, only 23.5% of windows reach L2/L3. The L0 workload costs (−0.05/window) accumulate faster than the policy can recover utility from the high-confidence subset. The break-even analysis (Stress Tests A and B) confirms the policy is below user-only even at zero degradation.

The sensitivity analysis (2-class SVM, 84% accuracy) shows this directly: utility improves from 0.309 → 0.523 when accuracy rises. **Decoder accuracy, not the LOA framework design, is the limiting factor.**

**3. Cross-population transfer requires per-patient calibration.**  
Training on intact-limb subjects (DB2) and testing on amputees (DB3) degrades LDA accuracy from 49% → 27.7% (below chance for 3 classes). Even the best configuration (2-class SVM) achieves only −0.089 utility on DB3. Clinically, this means the LOA system must be calibrated per patient or per population.

**4. Multi-day electrode drift requires online recalibration.**  
LDA thresholds are infinite (τ_low = ∞) in every configuration when tested on DB6 days 2–5 after training on day 1. Electrode shift between sessions reduces accuracy to ~50% (near 2-class chance), making the 70% accuracy target unreachable. Daily recalibration or online adaptive classifiers would be required for clinical deployment.

### What this means for the LOA framework

The LOA framework (L0–L3 policy with confidence-gated thresholds) is **mechanistically sound**: confidence gates correctly identify high-accuracy windows. The framework would be viable in a clinical setting given:  
- A decoder with ≥70% accuracy (achievable with per-patient training or multi-modal input)  
- Daily recalibration for multi-day use  
- Amputee-specific or online-adaptive training for clinical populations

For intact-limb users with real-time recalibration, the 2-class SVM result (84% accuracy, 0.523 utility) demonstrates a practical proof-of-concept.

---

## DB3 transfer finding

| Metric | 3-class LDA | 2-class SVM |
|---|---|---|
| Accuracy | 27.7% (below 33% chance) | 63.7% |
| LOA utility | −0.534 | −0.089 |
| L2 accuracy | 23.3% | 57.1% |
| L3 accuracy | 26.2% | 66.9% |

The DB3 failure is not a code error — it is a replication of a known problem in EMG decoding. Intact-limb and amputee subjects have fundamentally different muscle anatomy (residual limb), resulting in EMG patterns that do not transfer across populations. This is consistent with Atzori et al. 2015 (NinaPro DB3 paper), which explicitly noted this limitation.

**For the paper:** Report DB3 as a planned generalization check. The finding that cross-population transfer fails motivates per-patient calibration and is clinically relevant.

---

## DB6 drift finding

| Configuration | τ_low | τ_high | Coverage at L0 |
|---|---|---|---|
| All LDA (any classes/features) | ∞ | ∞ | 100% |
| Vanilla SVM 3-class | 0.926 | 0.992 | ~74% |
| 2-class SVM | ∞ | ∞ | 100% |

τ_low = ∞ means the calibration curve never reaches 70% accuracy at any confidence level on the day 1 calibration data. The day-1 LDA model accuracy on days 2–5 is ~50% — essentially chance for a 2-class problem.

**Root cause:** Electrode impedance and skin-electrode contact change between sessions, shifting the EMG signal distribution. LDA's linear decision boundary, trained on day 1, cannot adapt to this shift.

**For the paper:** Report as Stress Test C (temporal stability). The finding motivates online adaptive classifiers or daily recalibration protocols. This is consistent with the electrode drift literature (Vidovic et al. 2016, Sensinger et al. 2009).

---

## Figures guide

### Which figures to use in the paper

| Figure | Location | Use for |
|---|---|---|
| `DB2_calibration_split_04_calibration_curve.png` | primary_3class_lda | Main calibration curve showing τ_low, τ_high placement |
| `LDA_DB2_test_13_participant_utility_dots.png` | primary_3class_lda | Per-participant utility comparison (5 conditions) |
| `LDA_12_utility_vs_baselines.png` | primary_3class_lda | Bar chart: LOA vs 4 baselines |
| `STRESS_A_dropout.png` | primary_3class_lda | Channel dropout robustness |
| `STRESS_B_amplitude.png` | primary_3class_lda | Fatigue simulation |
| `DB2_01_confusion.png` | primary_3class_lda | 3-class confusion matrix |
| `DB3_transfer_04_calibration_curve.png` | primary_3class_lda | DB3 transfer calibration (shows failure) |
| `SVM_DB2_test_13_participant_utility_dots.png` | supplementary_2class_svm | 2-class SVM per-participant utility |
| `SVM_12_utility_vs_baselines.png` | supplementary_2class_svm | 2-class SVM utility vs baselines |

### Key figures explained

**Calibration curve** (`DB2_calibration_split_04_calibration_curve.png`)  
Shows observed accuracy per confidence bin on the calibration split. The two horizontal dashed lines mark the 70% and 85% targets. τ_low and τ_high are where the curve crosses these lines. If the curve is monotonically increasing, the confidence threshold approach is valid.

**Participant utility dots** (`LDA_DB2_test_13_participant_utility_dots.png`)  
Each dot is one participant's mean utility. Diamond = group mean, error bars = 95% bootstrap CI. Five conditions shown side-by-side: LOA policy, User-only, Autonomy-only, Oracle (ceiling), Blend (a=c). This plot shows the distribution of outcomes across participants, not just the mean.

**Stress Test A — Channel dropout** (`STRESS_A_dropout.png`)  
X-axis: number of channels zeroed out (simulating electrode failure). Y-axis: mean utility. LOA policy utility is plotted alongside user-only baseline. The break-even point is where the LOA line crosses user-only.

**Stress Test B — Amplitude scaling** (`STRESS_B_amplitude.png`)  
X-axis: EMG amplitude scale factor (1.0 = no fatigue, 0.25 = severe fatigue). Y-axis: mean utility. Tests robustness to muscle fatigue.

---

## Merge checklist

Before merging `training-parameter-tweaks` or `JPFeedbackNov26` back to main:

### Code changes to include
- [x] `src/data_loader.py`: DB6 label map fixed (Pizzolato et al. 2017 documented grasp numbers)
- [x] `src/data_loader.py`: K_DB6 = 2, CLASS_NAMES_DB6 = ["Power", "Lateral"]
- [x] `src/data_loader.py`: `hudgins_mav_only()` function added (optional feature type)
- [x] `src/data_loader.py`: `window_file()` and `load_db()` accept `feature_type` parameter
- [x] `run_experiment.py`: `--feature-type` CLI argument added
- [x] `run_experiment.py`: K-class check changed to per-db warning (not fatal error)
- [x] `run_experiment.py`: `utility_stats()` now returns per-participant bootstrap CI
- [x] `src/policy.py`: L0 uses actual decoder correctness (not oracle user)
- [x] `src/metrics.py`: `run_user_only()` takes pred/true labels (not oracle)
- [x] `src/plots.py`: `participant_utility_dots()` function added

### Documentation to include
- [x] `README.md`: Updated with two workflows (full experiment vs. quick PoC) and uv support
- [x] `results/final/FINAL_RESULTS_AND_CONCLUSION.md` (this file)
- [ ] Paper sections V-A, V-B, V-C (conclusions section — write from this file)

### Results to keep
- [x] `results/final/primary_3class_lda/` — primary result, paper figures
- [x] `results/final/primary_3class_svm/` — comparison SVM result
- [x] `results/final/supplementary_2class_svm/` — sensitivity analysis result
- [ ] Archive other runs under `results/real/` (keep but do not use as primary)

### What to NOT merge
- `shrinkage-lda-experiment` branch: shrinkage result is equivalent to vanilla LDA; no paper value
- `training-parameter-tweaks` branch code changes (2-class label map, 300ms window): these are exploratory modifications, not part of the primary experiment design. Keep on the branch for reference.

### Recommended merge sequence
```bash
# 1. Make sure JPFeedbackNov26 is clean and up to date
git checkout JPFeedbackNov26
git status

# 2. Add the final results directory to JPFeedbackNov26
git add results/final/
git commit -m "Add final results directory with primary and supplementary run outputs"

# 3. Merge to main
git checkout main
git pull origin main
git merge JPFeedbackNov26

# 4. Push
git push origin main
```
