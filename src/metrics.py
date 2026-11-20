"""
Metrics and baseline policies for the LOA experiment.

Rubric item 4 specifies:
  - Baselines: user-only, autonomy-only, oracle, simple blend
  - Primary metric: harm-weighted task utility
  - Statistics: 95% CIs (bootstrap), effect sizes (Cohen's d), paired tests
"""

from __future__ import annotations
import numpy as np
from typing import List, Dict
from src.policy import WindowLog


# ── Metric extraction ─────────────────────────────────────────────────────────

def total_utility(log: List[WindowLog]) -> float:
    return sum(e.utility for e in log)


def accuracy(log: List[WindowLog]) -> float:
    return float(np.mean([e.correct for e in log]))


def level_distribution(log: List[WindowLog]) -> Dict[str, float]:
    n = len(log)
    dist = {f"L{l}": 0.0 for l in range(4)}
    for e in log:
        dist[f"L{e.level}"] += 1 / n
    return dist


def device_authority_share(log: List[WindowLog]) -> float:
    """Fraction of windows where the device (blend or autonomy) holds authority."""
    return float(np.mean([e.action_source != "user" for e in log]))


# ── Baselines ─────────────────────────────────────────────────────────────────

def run_user_only(
    true_labels: np.ndarray,
    reward_correct: float = 1.0,
    cost_hold: float = -0.05,
    user_correct: np.ndarray = None,
    cost_wrong: float = -1.0,
) -> List[WindowLog]:
    """L0 for every window: user drives all decisions.
    user_correct=None -> oracle user (always right); otherwise a boolean array of per-window user
    correctness (same draws the LOA policy sees, so comparisons are paired)."""
    from src.policy import WindowLog, LEVEL_NAMES
    log = []
    for i, y in enumerate(true_labels):
        ok = True if user_correct is None else bool(user_correct[i])
        log.append(WindowLog(
            window_idx=i, c=0.0, r=0.0,
            level=0, level_name=LEVEL_NAMES[0],
            action_source="user",
            pred_label=int(y), true_label=int(y),
            correct=ok,
            utility=(reward_correct if ok else cost_wrong) + cost_hold,
        ))
    return log


def run_autonomy_only(
    pred_labels: np.ndarray,
    true_labels: np.ndarray,
    reward_correct: float = 1.0,
    cost_wrong: float = -2.0,
) -> List[WindowLog]:
    """Device drives all decisions at every window (like Dosen/Markovic fixed L3)."""
    from src.policy import WindowLog, LEVEL_NAMES
    log = []
    for i, (p, y) in enumerate(zip(pred_labels, true_labels)):
        correct = bool(p == y)
        util    = reward_correct if correct else cost_wrong
        log.append(WindowLog(
            window_idx=i, c=1.0, r=1.0,
            level=3, level_name=LEVEL_NAMES[3],
            action_source="autonomy",
            pred_label=int(p), true_label=int(y),
            correct=correct,
            utility=util,
        ))
    return log


def run_oracle(
    true_labels: np.ndarray,
    reward_correct: float = 1.0,
) -> List[WindowLog]:
    """Perfect decoder: always predicts the correct class."""
    from src.policy import WindowLog, LEVEL_NAMES
    log = []
    for i, y in enumerate(true_labels):
        log.append(WindowLog(
            window_idx=i, c=1.0, r=1.0,
            level=3, level_name=LEVEL_NAMES[3],
            action_source="autonomy",
            pred_label=int(y), true_label=int(y),
            correct=True,
            utility=reward_correct,
        ))
    return log


def run_blend(
    c_seq:       np.ndarray,
    pred_labels: np.ndarray,
    true_labels: np.ndarray,
    reward_correct: float = 1.0,
    cost_wrong:     float = -2.0,
    user_correct:   np.ndarray = None,
    cost_user_wrong: float = -1.0,
    seed: int = 42,
) -> List[WindowLog]:
    """
    Simple blend: outcome sampled from Bernoulli(c) — Dragan & Srinivasa (2013).
    alpha = c means the device contributes proportionally to its confidence.
    """
    from src.policy import WindowLog, LEVEL_NAMES
    rng = np.random.default_rng(seed)
    log = []
    for i, (c, p, y) in enumerate(zip(c_seq, pred_labels, true_labels)):
        # With probability c the device acts (correct iff decoder is right);
        # with probability 1-c the user acts (assumed correct).
        device_acts = rng.random() < c
        if device_acts:
            correct = bool(p == y)
            util    = reward_correct if correct else cost_wrong
            src     = "blend"
        else:
            correct = True if user_correct is None else bool(user_correct[i])
            util    = reward_correct if correct else cost_user_wrong
            src     = "user"
        log.append(WindowLog(
            window_idx=i, c=float(c), r=0.0,
            level=2, level_name=LEVEL_NAMES[2],
            action_source=src,
            pred_label=int(p), true_label=int(y),
            correct=correct,
            utility=util,
        ))
    return log


# ── Bootstrap confidence intervals ────────────────────────────────────────────

def bootstrap_ci(
    values: np.ndarray,
    stat_fn=np.mean,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple:
    """
    Nonparametric bootstrap 95% CI.

    Returns
    -------
    (lower, mean, upper)
    """
    rng  = np.random.default_rng(seed)
    boot = [stat_fn(rng.choice(values, size=len(values), replace=True))
            for _ in range(n_boot)]
    lo   = float(np.percentile(boot, 100 * alpha / 2))
    hi   = float(np.percentile(boot, 100 * (1 - alpha / 2)))
    return lo, float(stat_fn(values)), hi


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d effect size between two 1-D arrays."""
    pooled_std = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    if pooled_std == 0:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / pooled_std)


# ── Participant-level statistics ──────────────────────────────────────────────

def participant_stats(per_subj: dict, n_boot: int = 5000, seed: int = 42):
    """
    per_subj : {method: array (n_participants,)} of mean utility per participant (same order).

    Returns (ci, stats):
      ci    = {method: (lo, mean, hi)}  bootstrap over PARTICIPANTS
      stats = n_subjects; for user / autonomy / blend: mean_diff, dz (paired Cohen's d_z = mean(diff)/sd(diff)),
              exact-or-asymptotic Wilcoxon signed-rank p on the participant-level paired differences.
    The participant, not the 200 ms window, is the unit of analysis (windows are strongly autocorrelated).
    """
    import warnings
    from scipy.stats import wilcoxon
    ci = {k: bootstrap_ci(np.asarray(v, float), n_boot=n_boot, seed=seed) for k, v in per_subj.items()}
    loa = np.asarray(per_subj["LOA policy"], float)
    stats = {"n_subjects": int(len(loa))}
    for key, ref in (("user", "User-only"), ("autonomy", "Autonomy-only"), ("blend", "Blend (a=c)")):
        diff = loa - np.asarray(per_subj[ref], float)
        sd = float(diff.std(ddof=1)) if len(diff) > 1 else 0.0
        stats[f"mean_diff_vs_{key}"] = float(diff.mean())
        stats[f"dz_vs_{key}"] = float(diff.mean() / sd) if sd > 0 else (0.0 if diff.mean() == 0 else float("nan"))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                stats[f"p_vs_{key}"] = float(wilcoxon(diff).pvalue)
        except ValueError:                       # all differences identical (e.g. all zero)
            stats[f"p_vs_{key}"] = float("nan")
    return ci, stats
