"""Calibration curve, ECE, threshold selection and level assignment."""
import numpy as np

K = 3
BIN_EDGES = np.arange(0.3, 1.0001, 0.1)       # chance level for 3 classes is 0.333


def reliability(conf, correct, edges=BIN_EDGES):
    b = np.clip(np.digitize(conf, edges) - 1, 0, len(edges) - 2)
    n = np.bincount(b, minlength=len(edges) - 1)
    acc = np.array([correct[b == i].mean() if n[i] else np.nan for i in range(len(n))])
    mc = np.array([conf[b == i].mean() if n[i] else np.nan for i in range(len(n))])
    return n, acc, mc


def ece(conf, correct, edges=BIN_EDGES):
    n, acc, mc = reliability(conf, correct, edges)
    m = n > 0
    return float((n[m] / n.sum() * np.abs(acc[m] - mc[m])).sum())


def threshold_for(conf, correct, target, method="cumulative", min_n=30, k=K):
    """Smallest confidence tau whose observed accuracy meets `target` (np.inf if never).
    cumulative: accuracy of all windows with c >= tau (monotone, stable)
    bin:        accuracy inside the single bin starting at tau ('read it off the curve')"""
    if method == "bin":
        n, acc, _ = reliability(conf, correct)
        for i in range(len(n)):
            if n[i] >= min_n and acc[i] >= target:
                return float(BIN_EDGES[i])
        return np.inf
    for tau in np.linspace(1 / k, 0.999, 400):
        m = conf >= tau
        if m.sum() >= min_n and correct[m].mean() >= target:
            return float(tau)
    return np.inf


def assign_loa(conf, tau_low, tau_high):
    """Confidence-only view of the policy: 0 / 2 / 3 (L1 always on). The full policy with the
    context-reliability gate lives in src/policy.py."""
    return np.where(conf >= tau_high, 3, np.where(conf >= tau_low, 2, 0))
