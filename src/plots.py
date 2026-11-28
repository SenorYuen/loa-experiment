"""All figures for the LoA experiment."""
import numpy as np
from sklearn.metrics import auc, confusion_matrix, precision_recall_fscore_support, roc_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.calibration import BIN_EDGES, assign_loa, ece, reliability
from src.data_loader import CLASS_NAMES

K = len(CLASS_NAMES)
LEVEL_NAMES = {0: "L0", 2: "L2", 3: "L3"}
LEVEL_COLORS = {0: "#d62728", 2: "#ff9f1c", 3: "#2ca02c"}
TAU_COLORS = ["#ff9f1c", "#2ca02c"]


def _save(fig, outdir, name):
    fig.tight_layout()
    fig.savefig(outdir / f"{name}.png", dpi=160)
    plt.close(fig)


def confusion(y, pred, outdir, tag):
    cm = confusion_matrix(y, pred, labels=range(K))
    cmn = cm / cm.sum(1, keepdims=True).clip(1)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(cmn, vmin=0, vmax=1, cmap="Blues")
    for i in range(K):
        for j in range(K):
            ax.text(j, i, f"{cm[i, j]}\n({cmn[i, j]:.0%})", ha="center", va="center",
                    color="white" if cmn[i, j] > .5 else "black", fontsize=9)
    ax.set_xticks(range(K), CLASS_NAMES); ax.set_yticks(range(K), CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"Confusion matrix - {tag}")
    fig.colorbar(im, ax=ax, fraction=.046)
    _save(fig, outdir, f"{tag}_01_confusion")


def per_class_prf(y, pred, outdir, tag):
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=range(K), zero_division=0)
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(K)
    for i, (v, l) in enumerate([(p, "Precision"), (r, "Recall"), (f, "F1")]):
        ax.bar(x + (i - 1) * .26, v, .26, label=l)
    ax.set_xticks(x, CLASS_NAMES); ax.set_ylim(0, 1.05); ax.legend()
    ax.set_title(f"Per-class metrics - {tag}")
    _save(fig, outdir, f"{tag}_02_per_class_prf")


def roc_ovr(y, proba, outdir, tag):
    y = np.asarray(y)
    proba = np.asarray(proba)
    if proba.ndim != 2 or proba.shape[1] != K:
        raise ValueError(f"Expected probability scores with {K} class columns, got shape {proba.shape}")
    fig, ax = plt.subplots(figsize=(5, 4.5))
    curves = 0
    for k in range(K):
        positive = y == k
        if not positive.any() or positive.all():
            continue
        fpr, tpr, _ = roc_curve(positive, proba[:, k])
        ax.plot(fpr, tpr, label=f"{CLASS_NAMES[k]} (AUC {auc(fpr, tpr):.3f})")
        curves += 1
    ax.plot([0, 1], [0, 1], "k--", lw=.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(f"One-vs-rest ROC - {tag}")
    if curves:
        ax.legend(loc="lower right")
    else:
        ax.text(.5, .5, "ROC undefined: test data contains only one class",
                ha="center", va="center", transform=ax.transAxes)
    _save(fig, outdir, f"{tag}_03_roc_ovr")


def calibration_curve(conf, correct, taus, targets, outdir, tag):
    n, acc, mc = reliability(conf, correct)
    cen = (BIN_EDGES[:-1] + BIN_EDGES[1:]) / 2
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.3))
    a1.plot([0.3, 1], [0.3, 1], "k--", lw=.8, label="Perfect calibration")
    a1.plot(cen, acc, "o-", label="Observed accuracy per bin")
    for t, tg, c in zip(taus, targets, TAU_COLORS):
        a1.axhline(tg, color=c, ls=":", lw=1)
        if np.isfinite(t):
            a1.axvline(t, color=c, ls="--", lw=1.2, label=f"tau={t:.2f} (target {tg:.0%})")
    a1.set_xlabel("Confidence c (max class probability)"); a1.set_ylabel("Accuracy in bin")
    a1.set_xlim(.3, 1); a1.set_ylim(0, 1.02); a1.legend(fontsize=8)
    a1.set_title(f"Calibration curve - {tag}")
    a2.bar(cen, n, width=.085, color="#888"); a2.set_yscale("log")
    a2.set_xlabel("Confidence bin"); a2.set_ylabel("# windows (log)"); a2.set_title("Bin sample counts")
    _save(fig, outdir, f"{tag}_04_calibration_curve")
    fig, ax = plt.subplots(figsize=(5.5, 4))
    d = acc - mc
    ax.bar(cen, np.nan_to_num(d), width=.085, color=["#d62728" if v < 0 else "#1f77b4" for v in np.nan_to_num(d)])
    ax.axhline(0, color="k", lw=.8)
    ax.set_xlabel("Confidence bin"); ax.set_ylabel("accuracy - mean confidence")
    ax.set_title(f"Calibration error by bin (ECE={ece(conf, correct):.3f}) - {tag}\n(negative = over-confident)")
    _save(fig, outdir, f"{tag}_05_calibration_error")


def confidence_hist(conf, correct, taus, outdir, tag):
    fig, ax = plt.subplots(figsize=(6, 4))
    bins = np.linspace(1 / K, 1, 31)
    ax.hist(conf[correct], bins, alpha=.7, label="Correct", color="#2ca02c")
    ax.hist(conf[~correct], bins, alpha=.7, label="Incorrect", color="#d62728")
    for t, c in zip(taus, TAU_COLORS):
        if np.isfinite(t):
            ax.axvline(t, color=c, ls="--")
    ax.set_xlabel("Confidence"); ax.set_ylabel("# windows"); ax.legend()
    ax.set_title(f"Confidence distribution - {tag}")
    _save(fig, outdir, f"{tag}_06_confidence_hist")


def accuracy_vs_threshold(conf, correct, taus, targets, outdir, tag):
    grid = np.linspace(1 / K, 0.99, 200)
    acc = np.array([correct[conf >= g].mean() if (conf >= g).sum() >= 20 else np.nan for g in grid])
    cov = np.array([(conf >= g).mean() for g in grid])
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    ax.plot(grid, acc, label="Accuracy of windows with c >= threshold")
    ax.plot(grid, cov, label="Coverage (fraction of windows kept)")
    for t, tg, c in zip(taus, targets, TAU_COLORS):
        ax.axhline(tg, color=c, ls=":", lw=1)
        if np.isfinite(t):
            ax.axvline(t, color=c, ls="--")
    ax.set_xlabel("Confidence threshold"); ax.set_ylim(0, 1.02); ax.legend(fontsize=8)
    ax.set_title(f"Accuracy vs confidence threshold - {tag}")
    _save(fig, outdir, f"{tag}_07_accuracy_vs_threshold")


def risk_coverage(conf, correct, taus, outdir, tag):
    o = np.argsort(-conf)
    risk = np.cumsum(1 - correct[o]) / np.arange(1, len(o) + 1)
    cov = np.arange(1, len(o) + 1) / len(o)
    fig, ax = plt.subplots(figsize=(5.5, 4.3))
    ax.plot(cov, risk)
    for t, c, l in zip(taus, TAU_COLORS, ["tau_low", "tau_high"]):
        if np.isfinite(t):
            m = conf >= t
            ax.scatter(m.mean(), 1 - correct[m].mean(), color=c, zorder=3, label=f"{l}={t:.2f}")
    ax.set_xlabel("Coverage (fraction of windows acted on)"); ax.set_ylabel("Risk (error rate on those windows)")
    ax.set_title(f"Risk-coverage - {tag}"); ax.legend()
    _save(fig, outdir, f"{tag}_08_risk_coverage")


def confidence_timeline(d, conf, correct, levels, tau_low, tau_high, outdir, tag, max_win=300):
    s = d["subj"][0]
    idx = np.where(d["subj"] == s)[0]
    idx = idx[np.lexsort((d["t"][idx], d["sess"][idx], d["rep"][idx]))][:max_win]
    c, ok = conf[idx], correct[idx]
    lv = levels[idx]
    x = np.arange(len(idx)) * 0.1
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(x, c, color="k", lw=.8, alpha=.6)
    ax.scatter(x, c, c=[LEVEL_COLORS[l] for l in lv], s=14, zorder=3)
    ax.scatter(x[~ok], c[~ok], marker="x", color="k", s=30, zorder=4, label="Misclassified")
    if np.isfinite(tau_low): ax.axhline(tau_low, color=TAU_COLORS[0], ls="--", label=f"tau_low={tau_low:.2f}")
    if np.isfinite(tau_high): ax.axhline(tau_high, color=TAU_COLORS[1], ls="--", label=f"tau_high={tau_high:.2f}")
    for l, nm in LEVEL_NAMES.items():
        ax.scatter([], [], color=LEVEL_COLORS[l], label=nm)
    ax.set_ylim(.3, 1.02); ax.set_xlabel(f"Time (s) across labelled windows, subject {s}")
    ax.set_ylabel("Confidence"); ax.legend(ncol=6, fontsize=8, loc="lower center")
    ax.set_title(f"Confidence over time with LoA level - {tag}")
    _save(fig, outdir, f"{tag}_09_confidence_timeline")


def per_class_reliability(y, proba, outdir, tag):
    edges = np.linspace(0, 1, 11)
    cen = (edges[:-1] + edges[1:]) / 2
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", lw=.8)
    for k in range(K):
        yk = (y == k).astype(float)
        b = np.clip(np.digitize(proba[:, k], edges) - 1, 0, 9)
        pts = [(cen[i], yk[b == i].mean()) for i in range(10) if (b == i).sum() >= 10]
        if pts:
            ax.plot(*zip(*pts), "o-", label=CLASS_NAMES[k])
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed frequency")
    ax.set_title(f"Per-class (one-vs-rest) reliability - {tag}"); ax.legend()
    _save(fig, outdir, f"{tag}_10_per_class_reliability")


def level_summary(rows, outdir, tag="ALL"):
    names = [r["condition"] for r in rows]
    x = np.arange(len(rows))
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(17, 4.8))
    bottom = np.zeros(len(rows))
    for l in (0, 2, 3):
        v = np.array([r[f"frac_{LEVEL_NAMES[l]}"] for r in rows])
        a1.bar(x, v, bottom=bottom, color=LEVEL_COLORS[l], label=LEVEL_NAMES[l]); bottom += v
    a1.set_ylabel("Fraction of windows"); a1.set_title("LoA occupancy by condition"); a1.legend()
    a2.plot(x, [r["accuracy"] for r in rows], "o-", label="Accuracy")
    a2.plot(x, [r["mean_conf"] for r in rows], "s--", label="Mean confidence")
    a2.set_ylim(0, 1.02); a2.legend(); a2.set_title("Accuracy vs confidence by condition")
    for i, l in enumerate((0, 2, 3)):
        v = [r[f"acc_{LEVEL_NAMES[l]}"] for r in rows]
        a3.bar(x + (i - 1) * .27, np.nan_to_num(v), .27, color=LEVEL_COLORS[l], label=LEVEL_NAMES[l])
    a3.set_ylim(0, 1.02); a3.legend()
    a3.set_title("Accuracy within each LoA level\n(hypothesis check: should rise L0 < L2 < L3)")
    for a in (a1, a2, a3):
        a.set_xticks(x, names, rotation=30, ha="right")
    _save(fig, outdir, f"{tag}_11_loa_summary")


def utility_bars(table, outdir, tag):
    """table: {condition: {policy_name: (lo, mean, hi)}}"""
    conds = list(table)
    pols = list(next(iter(table.values())))
    fig, ax = plt.subplots(figsize=(max(8, 2.2 * len(conds)), 4.5))
    w = .8 / len(pols)
    for i, p in enumerate(pols):
        m = np.array([table[c][p][1] for c in conds])
        err = np.array([[table[c][p][1] - table[c][p][0] for c in conds],
                        [table[c][p][2] - table[c][p][1] for c in conds]])
        ax.bar(np.arange(len(conds)) + (i - (len(pols) - 1) / 2) * w, m, w, yerr=err, capsize=2, label=p)
    ax.axhline(0, color="k", lw=.5, ls="--")
    ax.set_xticks(range(len(conds)), conds, rotation=20, ha="right")
    ax.set_ylabel("Harm-weighted utility per window"); ax.legend(fontsize=8, ncol=3)
    ax.set_title(f"LOA policy vs baselines (95% bootstrap CI) - {tag}")
    _save(fig, outdir, f"{tag}_12_utility_vs_baselines")


def participant_utility_dots(u_part, ci, outdir, tag):
    """
    Per-participant utility dot plot with 95% bootstrap CI over participants.

    u_part : dict  {policy_name: 1-D array of per-participant mean utilities}
    ci     : dict  {policy_name: (lo, mean, hi)}
    """
    pols = list(u_part)
    n_pols = len(pols)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    fig, ax = plt.subplots(figsize=(max(7, 1.4 * n_pols), 5))
    for i, pol in enumerate(pols):
        vals = u_part[pol]
        lo, mn, hi = ci[pol]
        x = i + np.random.default_rng(i).uniform(-0.15, 0.15, len(vals))
        ax.scatter(x, vals, s=28, color=colors[i % len(colors)], alpha=0.7, zorder=3)
        ax.errorbar(i, mn, yerr=[[mn - lo], [hi - mn]],
                    fmt="D", markersize=7, capsize=5, lw=1.8,
                    color=colors[i % len(colors)], label=f"{pol} ({mn:.3f})")
    ax.axhline(0, color="k", lw=0.6, ls="--")
    ax.set_xticks(range(n_pols), pols, rotation=20, ha="right")
    ax.set_ylabel("Mean utility per window (per participant)")
    ax.set_title(f"Per-participant utility — {tag}\n"
                 f"dots = participants, diamond = mean, bars = 95% bootstrap CI over participants")
    ax.legend(fontsize=8, loc="upper right")
    _save(fig, outdir, f"{tag}_13_participant_utility_dots")


def stress_curve(xs, loa, user, xlabel, title, outdir, name, invert=False):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(xs, loa, "o-", label="LOA policy")
    ax.plot(xs, user, "s--", label="User-only", color="#c44e52")
    ax.set_xlabel(xlabel); ax.set_ylabel("Mean utility per window"); ax.set_title(title); ax.legend()
    if invert:
        ax.invert_xaxis()
    _save(fig, outdir, name)
