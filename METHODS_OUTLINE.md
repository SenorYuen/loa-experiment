# Section IV — Operationalization and Methods (draft for paper)
*Addresses rubric items #3, #4, #5, #6, #7*

---

## A. Data Sources

### NinaPro DB2
Surface EMG recorded from **40 intact-limb participants** using 12-channel Delsys
Trigno wireless sensors at **2000 Hz**. Participants performed 49 movements
(Exercises E1–E3), each repeated 6 times. Exercise E3 covers functional grasps
most relevant to prosthetic use. We use movements 1–15 from Exercises E2 and E3
and restrict to **6 channels** to match our target clinical hardware. Data were
downloaded from https://ninapro.hevs.ch/ (DB2, accessed November 2026) [26].

*Limitations:* DB2 participants are intact-limb; electrode placement and muscle
morphology differ from amputees. Claims about amputee performance are therefore
not made from DB2 data alone.

### NinaPro DB3
Same protocol applied to **11 participants with transradial amputation** [36].
Used for a generalization check: if the decoder trained on DB2 intact-limb
subjects transfers in confidence structure to DB3 amputees, the LOA policy
thresholds are likely portable. Treated as an independent held-out population.

### NinaPro DB6
**10 participants**, 7 grasps, **5 days × 2 sessions each** [37]. Provides
within- and between-day electrode-shift and fatigue variation. Used exclusively
for Stress Test A (channel dropout simulation) and Stress Test B (amplitude
scaling), where features drift systematically across sessions.

### Quality checks
Before training: (1) channels with standard deviation < 1 µV across a session
are flagged as contact failures and excluded; (2) repetitions with more than 20%
of windows labelled as rest are discarded; (3) class label consistency across
exercises is verified against the published codebook.

---

## B. Feature Extraction

Each 200 ms window (400 samples at 2000 Hz) with 100 ms overlap (step = 200 samples)
is described by four time-domain features per channel — mean absolute value (MAV),
zero-crossing count (ZC), slope sign change (SSC), and waveform length (WL) [15] —
yielding a **24-dimensional** feature vector (6 channels × 4 features). Features
are z-scored using training-set statistics before all classifiers.

Window length follows Smith et al. [25], who showed 150–250 ms balances
classification error and controller delay; 200 ms is the harness clock period.

---

## C. Decoder

Two decoders are trained independently:

| Decoder | Algorithm | Calibration |
|---------|-----------|-------------|
| Primary   | Linear Discriminant Analysis (LDA) | Isotonic regression (Platt; 3-fold CV) |
| Secondary | SVM, RBF kernel, C = 1.0 | None (probability=True in scikit-learn) |

**Train/test split:** leave-one-subject-out (LOSO). The final held-out subject
(the last in alphabetical order per database) is never seen during training or
threshold selection. Remaining subjects provide a 5-fold inner split for the
calibration wrapper.

**Confidence** c is the max posterior probability over the 15 instances:
c = max_k P(class=k | window). This scalar is the sole input to the LOA policy.
- Note: 15 was chosen due to computation limitations; NinaPro DB2 contains 49 total movements, so 15 were arbitrarily chosen for the initial submission to gather preliminary results. A combination of results are chosen from E2 and E3 bins in DB2. 

**Calibration curves** (Notebook 01, Figure A1): c is binned in 0.1-wide intervals;
observed accuracy per bin is plotted. Thresholds are set where calibration curves
cross target accuracies:

- **τ_low** = smallest c where observed accuracy ≥ 60% → enter L2
- **τ_high** = smallest c where observed accuracy ≥ 85% → enter L3

Both thresholds are **fixed before the main evaluation** (registered here) and
not adjusted after seeing LOA policy outcomes.

---

## D. LOA Policy

The policy assigns one of four levels to each 200 ms window:

```
if c >= tau_high AND r >= rho:   level = L3 (Device-led)
elif c >= tau_low:               level = L2 (Co-pilot)
else:                            level = L0 (Direct, L1 safety always active)
```

Context reliability r is simulated as r ~ N(0.72, 0.08), clipped to [0,1],
representing the accuracy of an on-board object-recognition system at typical
test conditions (ρ = 0.70). Varying r is a planned sensitivity analysis.

---

## E. Baselines (four required by rubric)

| Baseline | Rule | Models |
|----------|------|--------|
| **User-only** | Level = L0 always; user is oracle (correct every window) | Lower bound on device utility; upper bound on safety |
| **Autonomy-only** | Level = L3 always; device acts every window | Upper bound on delegation; equivalent to Dosen 2010 |
| **Oracle** | Level = L3 always; perfect decoder (c=1, always correct) | Theoretical ceiling |
| **Simple blend** | α = c; device acts with probability c (Dragan & Srinivasa, 2013 [33]) | Continuous blending baseline |

---

## F. Primary Metric

**Harm-weighted task utility per window:**

```
utility = +1.0   if action is correct
utility = -2.0   if device-initiated action is wrong (wrong grasp type)
utility = -0.05  per window spent at L0 (user workload cost)
```

The harm weight (–2.0) reflects the cost of a device imposing a wrong grasp type,
adapted from the harm matrix in the harness specification. The workload cost
(–0.05) is a per-window penalty for not offloading any decision — capturing the
cognitive burden documented in [2],[3]. Secondary metrics: classification accuracy,
LOA level distribution, device authority share.

---

## G. Statistical Analysis

For each condition (LOA + 4 baselines) on the held-out test set:

- **Mean utility** ± **95% bootstrap CI** (n = 2000 resamples, `numpy.random.default_rng(42)`)
- **Paired comparison**: LOA policy vs. user-only and vs. autonomy-only —
  Wilcoxon signed-rank test (non-parametric; per-window utilities are non-normal)
- **Effect size**: Cohen's d (pooled SD)
- Results are reported at the **participant level** (one utility score per
  held-out subject) to avoid pseudoreplication

---

## H. Independent Variables and Stress Tests

| IV | Levels | Purpose |
|----|--------|---------|
| Decoder type | LDA, SVM | Tests whether τ thresholds generalise across model families |
| Channel dropout | 0, 1, 2, 3 of 6 channels zeroed | Simulates electrode contact failure (rubric: "stress test") |
| Amplitude scaling | ×1.0, ×0.75, ×0.50, ×0.25 on MAV/WL features | Simulates muscle fatigue (signal amplitude reduction) |

Break-even point: the dropout level (or scale factor) at which LOA policy utility
first falls **below user-only utility**. This is reported explicitly in the Results
section as the boundary of safe operation.

---

## I. Second Validation Leg — System Classification (Rubric #5)

**Five systems** from the literature are independently coded into the L0–L3 scheme:

| System | Source |
|--------|--------|
| Dosen et al. 2010 | [20] |
| Markovic et al. 2015 | [21] |
| Ghazaei et al. 2017 | [22] |
| Zhuang et al. 2019 | [23] |
| Trout et al. 2022 | [38] |

**Procedure:** Each rater reads the methods section of each paper independently
and codes the four decision points (Initiate, Select, Force, Release) as U/A/B/?.
Level is assigned using the Table I entry rules. Disagreements are resolved by
discussion and documented as a finding.

**Pilot inter-rater agreement:** Cohen's κ computed on level assignments (Notebook 03).
Target κ ≥ 0.61 (substantial; Landis & Koch, 1977).

Five systems is sufficient to cover the three distinct LOA regions observed in the
literature (device pre-shapes only, device selects grasp, device sets force), and
to test whether systems that share an LOA level differ in observable behaviour
(the assignment rule check from Session 1 background material).

---

## J. IEEE Dataset References (for paper reference list)

**[26]** M. Atzori et al., "Electromyography data for non-invasive naturally-controlled
robotic hand prostheses," *Sci. Data*, vol. 1, Art. no. 140053, Dec. 2014,
doi: 10.1038/sdata.2014.53.
*(NinaPro DB2 — primary training database)*

**[36]** M. Atzori et al., "Characterization of a benchmark database for myoelectric
movement classification," *IEEE Trans. Neural Syst. Rehabil. Eng.*, vol. 23, no. 1,
pp. 73–83, Jan. 2015, doi: 10.1109/TNSRE.2014.2328495.
*(NinaPro DB3 — transradial amputee database)*

**[37]** S. Pizzolato et al., "Comparison of six electromyography acquisition setups
on hand movement classification tasks," *PLOS ONE*, vol. 12, no. 10, Art. no.
e0186132, Oct. 2017, doi: 10.1371/journal.pone.0186132.
*(NinaPro DB6 — multi-day electrode shift and fatigue)*

**[38]** M. A. Trout, T. C. Hansen, C. D. Olsen, D. J. Warren, J. L. Segil, and
J. A. George, "Shared-control decreases the physical and cognitive demands of
maintaining a secure grip," in *Proc. Myoelectric Controls Symp. (MEC 2022)*,
Fredericton, NB, Canada, 2022.
*(Trout 2022 — second validation leg; fifth classified system)*

**[39]** M. Ortiz-Catalan, B. Håkansson, and R. Brånemark, "An osseointegrated
human-machine gateway for long-term sensory feedback and motor control of artificial
limbs," *Sci. Transl. Med.*, vol. 6, no. 257, Art. no. 257re6, Oct. 2014,
doi: 10.1126/scitranslmed.3008933.
*(BioPatRec platform — cited for multi-session adaptation methodology)*
