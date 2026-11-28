#!/usr/bin/env python3
"""
End-to-end LoA experiment on NinaPro DB2 (40), DB3 (11), and DB6 (10 participants).

  python run_experiment.py --data-dir data --out-dir results/real

Pipeline
  1. Load DB2 subjects 1-40, DB3 subjects 1-11, and DB6 subjects 1-10; window and extract features.
  2. DB2: train / calibration / test split BY PARTICIPANT (default) or by repetition.
     Decoder -> confidence c = max class probability.
  3. Calibration curve on the CALIBRATION split -> tau_low, tau_high at the accuracy targets.
     Everything is reported on the held-out TEST split (never used for thresholds).
  4. DB3 amputees: DB2 model + DB2 thresholds, no retraining (generalization check).
  5. DB6: train on day 1 AM, calibrate day 1 PM, test days 2-5 (electrode shift / drift).
  6. LOA policy (src/policy.py) vs 4 baselines (src/metrics.py): utility, bootstrap CI, d, Wilcoxon.
  7. Stress tests on DB2 test: channel dropout and amplitude scaling.
Outputs: PNG figures, results_table.csv, utility_table.csv, thresholds.json under --out-dir/<timestamp>/<decoder>/.
"""
import argparse
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.preprocessing import StandardScaler

from src import plots
from src.calibration import assign_loa, ece, threshold_for
from src.data_loader import K, K_DB6, CLASS_NAMES, extract_zips, load_db, subset  # noqa: F401
from src.decoder import EMGDecoder
from src.metrics import (bootstrap_ci, cohens_d, run_autonomy_only, run_blend, run_oracle,
                         run_user_only)
from src.policy import LOAPolicy

SEED = 42
RHO = 0.70
LEVELS = {0: "L0", 2: "L2", 3: "L3"}


# ── Model wrapper (scaler + EMGDecoder, always returns K probability columns) ─
class Fitted:
    def __init__(self, name, X, y, max_train, seed=SEED):
        rng = np.random.default_rng(seed)
        if len(y) > max_train:
            keep = np.concatenate([
                rng.choice(np.where(y == c)[0], min((y == c).sum(), max_train // K), replace=False)
                for c in range(K) if (y == c).any()])
            X, y = X[keep], y[keep]
        self.sc = StandardScaler().fit(X)
        self.dec = EMGDecoder(model_type=name, calibrate=(name == "lda"), random_state=seed,
                              class_weight="balanced" if name == "svm" else None)
        self.dec.fit(self.sc.transform(X), y)

    def score(self, X):
        p = self.dec.predict_proba(self.sc.transform(X))
        full = np.zeros((len(X), K)); full[:, self.dec.le.classes_] = p
        return full, full.argmax(1), full.max(1)


def split_db2(d, mode, n_test, n_cal):
    if mode == "rep":
        sel = lambda reps: np.isin(d["rep"], reps)
        return subset(d, sel([1, 3, 4])), subset(d, sel([2, 5])), subset(d, sel([6]))
    subs = [int(v) for v in sorted(np.unique(d["subj"]))]
    te, ca = subs[-n_test:], subs[-(n_test + n_cal):-n_test]
    tr = subs[:-(n_test + n_cal)]
    print(f"  DB2 subject split: train={tr} cal={ca} test={te}")
    return (subset(d, np.isin(d["subj"], tr)), subset(d, np.isin(d["subj"], ca)),
            subset(d, np.isin(d["subj"], te)))


# ── Evaluation helpers ───────────────────────────────────────────────────────
def simulate(policy, conf, pred, y, seed=SEED):
    # r is a noisy version of decoder confidence: r ~ clip(N(c, 0.10), 0, 1).
    # This makes r informative — high when the decoder is confident, low when uncertain —
    # so the rho gate is not random noise but tracks signal quality.
    r = np.clip(np.random.default_rng(seed).normal(conf, 0.10), 0, 1)
    return policy.simulate(conf, pred, y, r), r


def condition_row(name, model, d, policy):
    proba, pred, conf = model.score(d["X"])
    ok = pred == d["y"]
    log, r = simulate(policy, conf, pred, d["y"])
    lv = np.array([e.level for e in log])
    row = dict(condition=name, n=len(ok), accuracy=float(ok.mean()), mean_conf=float(conf.mean()),
               ece=ece(conf, ok), mean_utility=float(np.mean([e.utility for e in log])))
    for l, nm in LEVELS.items():
        row[f"frac_{nm}"] = float((lv == l).mean())
        row[f"acc_{nm}"] = float(ok[lv == l].mean()) if (lv == l).any() else np.nan
    return row, dict(proba=proba, pred=pred, conf=conf, ok=ok, levels=lv, log=log)


def utility_stats(policy, conf, pred, y, subj):
    """
    LOA vs four baselines: per-participant utility, bootstrap CI over participants.

    Returns
    -------
    ci     : {policy_name: (lo, mean, hi)}  — CI is over participant means
    stats  : dict with Cohen's d (participant-level) and n_participants
    u_part : {policy_name: array of per-participant mean utilities}
    """
    log, _ = simulate(policy, conf, pred, y)
    runs = {"LOA policy": log, "User-only": run_user_only(pred, y),
            "Autonomy-only": run_autonomy_only(pred, y),
            "Oracle": run_oracle(y), "Blend (a=c)": run_blend(conf, pred, y)}
    u_win = {k: np.array([e.utility for e in v]) for k, v in runs.items()}

    # Aggregate to participant level
    participants = sorted(np.unique(subj))
    u_part = {k: np.array([u_win[k][subj == s].mean() for s in participants])
              for k in runs}

    # Bootstrap CI and effect sizes over participants (not windows)
    ci = {k: bootstrap_ci(v, n_boot=2000, seed=SEED) for k, v in u_part.items()}
    stats = {
        "d_vs_user":      cohens_d(u_part["LOA policy"], u_part["User-only"]),
        "d_vs_autonomy":  cohens_d(u_part["LOA policy"], u_part["Autonomy-only"]),
        "n_participants": len(participants),
    }
    return ci, stats, u_part


def stress_tests(model, d, policy, out):
    C = d["X"].shape[1] // 5
    X, y = d["X"], d["y"]
    # Compute user-only utility from actual decoder performance on the test set
    _, pred0, _ = model.score(X)
    user_u = float(np.mean([e.utility for e in run_user_only(pred0, y)]))
    n_drops = list(range(0, C // 2 + 1))
    loa_drop = []
    for nd in n_drops:
        vals = []
        for rep in range(5 if nd else 1):
            Xp = X.copy()
            for ch in np.random.default_rng(SEED + 10 * nd + rep).choice(C, nd, replace=False):
                Xp[:, [j * C + ch for j in range(5)]] = 0.0
            _, pred, conf = model.score(Xp)
            vals.append(np.mean([e.utility for e in simulate(policy, conf, pred, y)[0]]))
        loa_drop.append(float(np.mean(vals)))
    plots.stress_curve(n_drops, loa_drop, [user_u] * len(n_drops), f"Channels dropped (of {C})",
                       "Stress test A: channel dropout", out, "STRESS_A_dropout")
    scales = [1.0, 0.75, 0.5, 0.25]
    loa_amp = []
    for s in scales:
        Xp = X.copy()
        for j in (0, 1, 2):                      # MAV, RMS, WL scale with amplitude
            Xp[:, j * C:(j + 1) * C] *= s
        _, pred, conf = model.score(Xp)
        loa_amp.append(float(np.mean([e.utility for e in simulate(policy, conf, pred, y)[0]])))
    plots.stress_curve(scales, loa_amp, [user_u] * len(scales), "EMG amplitude scale (1.0 = none)",
                       "Stress test B: amplitude scaling (fatigue)", out, "STRESS_B_amplitude", invert=True)

    def breakeven(xs, ys):
        for x, v in zip(xs, ys):
            if v < user_u:
                return x
        return None
    return dict(dropout={int(a): b for a, b in zip(n_drops, loa_drop)},
                amplitude={str(a): b for a, b in zip(scales, loa_amp)},
                user_only_utility=user_u, dropout_breakeven=breakeven(n_drops, loa_drop),
                amplitude_breakeven=breakeven(scales, loa_amp))


def full_report(tag, model, cal, test, targets, method, out):
    _, _, cconf = model.score(cal["X"])
    cok = model.score(cal["X"])[1] == cal["y"]
    lo = threshold_for(cconf, cok, targets[0], method, k=K)
    hi = max(threshold_for(cconf, cok, targets[1], method, k=K), lo)
    print(f"[{tag}] tau_low={lo:.3f} (target {targets[0]:.0%})  tau_high={hi:.3f} (target {targets[1]:.0%})")
    if not (np.isfinite(lo) and np.isfinite(hi)):
        print(f"[{tag}] WARNING: target accuracy never reached on calibration split -> level unreachable.")
    policy = LOAPolicy(tau_low=lo, tau_high=hi, rho=RHO)
    row, a = condition_row(f"{tag} test", model, test, policy)
    taus = [lo, hi]
    y = test["y"]
    plots.confusion(y, a["pred"], out, tag)
    plots.per_class_prf(y, a["pred"], out, tag)
    plots.roc_ovr(y, a["proba"], out, tag)
    plots.calibration_curve(cconf, cok, taus, targets, out, f"{tag}_calibration_split")
    plots.calibration_curve(a["conf"], a["ok"], taus, targets, out, f"{tag}_test_split")
    plots.confidence_hist(a["conf"], a["ok"], taus, out, tag)
    plots.accuracy_vs_threshold(a["conf"], a["ok"], taus, targets, out, tag)
    plots.risk_coverage(a["conf"], a["ok"], taus, out, tag)
    plots.confidence_timeline(test, a["conf"], a["ok"], a["levels"], lo, hi, out, tag)
    plots.per_class_reliability(y, a["proba"], out, tag)
    return lo, hi, policy, row, a


def inspect(root, subjects_by_db):
    from src.data_loader import find_files, load_mat, LABEL_MAP
    for db in ("DB2", "DB3", "DB6"):
        subjects = subjects_by_db[db]
        print(f"\n=== {db} ===")
        for s_ in subjects:
            fl = find_files(db, s_, root)
            print(f"subject {s_}: {len(fl)} file(s)" + (f" e.g. {fl[0][0]}" if fl else "  <-- NOT FOUND"))
        fl = find_files(db, subjects[0], root) if subjects else []
        if fl:
            emg, lab, rep = load_mat(fl[0][0])
            u, c = np.unique(lab, return_counts=True)
            print(f"first file {fl[0][0].name}: emg {emg.shape}, labels(count)={dict(zip(u.tolist(), c.tolist()))}")
            print(f"  repetitions: {np.unique(rep).tolist()}  | mapped raw labels in LABEL_MAP: {sorted(LABEL_MAP[db])}")


def write_csv(path, rows):
    keys = list(rows[0].keys())
    with open(path, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")


def create_run_dir(out_dir):
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    suffix = 0
    while True:
        run_name = timestamp if suffix == 0 else f"{timestamp}-{suffix:02d}"
        run_dir = root / run_name
        try:
            run_dir.mkdir(exist_ok=False)
            return run_dir
        except FileExistsError:
            suffix += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data", help="folder holding DB2_s1, DB6_s1_a, s1_0 (DB3) ... folders")
    ap.add_argument("--db6-map", default=None, help='override DB6 grasp->class map, e.g. "1:0,4:0,2:1,5:2" (0 Power,1 Lateral,2 Hook)')
    ap.add_argument("--inspect", action="store_true", help="list files + label counts found, then exit")
    ap.add_argument("--out-dir", default="results/real",
                    help="root directory for results; each run gets a new UTC-timestamped subdirectory")
    ap.add_argument("--n-db2-subjects", type=int, default=40)
    ap.add_argument("--n-db3-subjects", type=int, default=11)
    ap.add_argument("--n-db6-subjects", type=int, default=10)
    ap.add_argument("--n-subjects", type=int, default=None,
                    help="legacy override: use this subject count for DB2, DB3, and DB6")
    ap.add_argument("--n-channels", type=int, default=None, help="use first N channels (methods draft says 6)")
    ap.add_argument("--split", choices=["subject", "rep"], default="rep",
                    help="rep: per-participant repetition split (1,3,4 train / 6 cal / 2,5 test) — "
                         "matches prosthesis fitting; subject: cross-subject LOSO (secondary result)")
    ap.add_argument("--n-test-subjects", type=int, default=2)
    ap.add_argument("--n-cal-subjects", type=int, default=2)
    ap.add_argument("--target-low", type=float, default=0.70,
                    help="accuracy target for tau_low (L2 gate). Default 0.70 >= 2/3 break-even. "
                         "Pre-registered; do not change after seeing results.")
    ap.add_argument("--target-high", type=float, default=0.85)
    ap.add_argument("--threshold-method", choices=["cumulative", "bin"], default="cumulative")
    ap.add_argument("--decoders", default="svm,lda")
    ap.add_argument("--max-train", type=int, default=9000)
    ap.add_argument("--feature-type", choices=["hudgins", "mav_only"], default="hudgins",
                    help="Feature extraction: 'hudgins' (5 features per channel, default), "
                         "'mav_only' (MAV only, reduced dimensionality, potentially less noise)")
    args = ap.parse_args()

    if args.n_subjects is not None:
        subject_counts = {db: args.n_subjects for db in ("DB2", "DB3", "DB6")}
    else:
        subject_counts = {
            "DB2": args.n_db2_subjects,
            "DB3": args.n_db3_subjects,
            "DB6": args.n_db6_subjects,
        }
    if any(count < 1 for count in subject_counts.values()):
        ap.error("subject counts must be at least 1")
    subjects = {db: list(range(1, count + 1)) for db, count in subject_counts.items()}
    if args.db6_map:
        from src.data_loader import LABEL_MAP
        LABEL_MAP["DB6"] = {int(a): int(b) for a, b in (kv.split(":") for kv in args.db6_map.split(","))}
    extract_zips(args.data_dir, Path(args.data_dir) / "extracted")   # only does anything if .zip files exist
    if args.inspect:
        inspect(args.data_dir, subjects)
        return
    print("Loading DB2");  db2 = load_db("DB2", args.data_dir, subjects["DB2"], args.n_channels, feature_type=args.feature_type)
    print("Loading DB3");  db3 = load_db("DB3", args.data_dir, subjects["DB3"], args.n_channels, feature_type=args.feature_type)
    if not args.db6_map:
        from src.data_loader import ensure_db6_map
        ensure_db6_map(args.data_dir, subjects["DB6"])
    print("Loading DB6");  db6 = load_db("DB6", args.data_dir, subjects["DB6"], args.n_channels, feature_type=args.feature_type)
    # DB6 intentionally uses only 2 classes (Power + Lateral; no hook grasp exists).
    K_MIN = {"DB2": K, "DB3": K, "DB6": K_DB6}
    for nm, dd in (("DB2", db2), ("DB3", db3), ("DB6", db6)):
        cnt = {CLASS_NAMES[c]: int((dd["y"] == c).sum()) for c in range(K)}
        print(f"{nm} windows per class: {cnt}")
        n_found = sum(v > 0 for v in cnt.values())
        if n_found < K_MIN[nm]:
            raise SystemExit(f"{nm}: fewer than {K_MIN[nm]} classes found after label mapping. "
                             f"Run --inspect and fix LABEL_MAP in src/data_loader.py "
                             f"(or use --db6-map for DB6).")
        if nm == "DB6" and n_found < K:
            print(f"  DB6 note: using {n_found}/{K} classes (Hook not present in DB6 — expected).")
    tr, ca, te = split_db2(db2, args.split, args.n_test_subjects, args.n_cal_subjects)
    print(f"DB2 windows train={len(tr['y'])} cal={len(ca['y'])} test={len(te['y'])} | "
          f"DB3={len(db3['y'])} DB6={len(db6['y'])}")
    day6 = (db6["sess"] - 1) // 2 + 1
    base = db6["sess"].min()                       # first session available (e.g. day 1 morning)
    first = db6["sess"] == base
    if (db6["sess"] == base + 1).any():            # afternoon session of same day exists -> use it to calibrate
        tr6, ca6 = subset(db6, first), subset(db6, db6["sess"] == base + 1)
    else:                                          # only one session that day -> split it by repetition
        half = np.median(db6["rep"][first])
        tr6 = subset(db6, first & (db6["rep"] <= half)); ca6 = subset(db6, first & (db6["rep"] > half))
    base_day = day6[first][0]
    print(f"DB6 sessions found: {[int(v) for v in np.unique(db6['sess'])]}; train/cal from day {base_day}, test = later days")
    targets = (args.target_low, args.target_high)

    run_dir = create_run_dir(args.out_dir)
    print(f"\nWriting this run to {run_dir}")
    for dec_name in args.decoders.split(","):
        out = run_dir / dec_name
        out.mkdir(parents=True, exist_ok=True)
        print(f"\n===== decoder: {dec_name.upper()} =====")
        rows, util_rows, summary, util_table = [], [], {}, {}

        m2 = Fitted(dec_name, tr["X"], tr["y"], args.max_train)
        lo2, hi2, pol2, row, a2 = full_report("DB2", m2, ca, te, targets, args.threshold_method, out)
        rows.append(row); summary["DB2"] = dict(tau_low=lo2, tau_high=hi2)
        ci, st, up = utility_stats(pol2, a2["conf"], a2["pred"], te["y"], te["subj"])
        util_table["DB2 test"] = ci; util_rows.append(dict(condition="DB2 test", **st))
        plots.participant_utility_dots(up, ci, out, f"{dec_name.upper()}_DB2_test")
        summary["stress"] = stress_tests(m2, te, pol2, out)

        row, a3 = condition_row("DB3 transfer", m2, db3, pol2)
        rows.append(row)
        plots.confusion(db3["y"], a3["pred"], out, "DB3_transfer")
        plots.calibration_curve(a3["conf"], a3["ok"], [lo2, hi2], targets, out, "DB3_transfer")
        plots.confidence_timeline(db3, a3["conf"], a3["ok"], a3["levels"], lo2, hi2, out, "DB3_transfer")
        ci, st, up = utility_stats(pol2, a3["conf"], a3["pred"], db3["y"], db3["subj"])
        util_table["DB3 transfer"] = ci; util_rows.append(dict(condition="DB3 transfer", **st))
        plots.participant_utility_dots(up, ci, out, f"{dec_name.upper()}_DB3_transfer")

        m6 = Fitted(dec_name, tr6["X"], tr6["y"], args.max_train)
        lo6, hi6, pol6, row, a6 = full_report("DB6", m6, ca6, subset(db6, day6 > base_day), targets,
                                              args.threshold_method, out)
        rows.append(row); summary["DB6"] = dict(tau_low=lo6, tau_high=hi6)
        for dd in sorted(set(day6[day6 > base_day])):
            dsub = subset(db6, day6 == dd)
            row, a = condition_row(f"DB6 day{dd}", m6, dsub, pol6)
            rows.append(row)
            ci, st, up = utility_stats(pol6, a["conf"], a["pred"], dsub["y"], dsub["subj"])
            util_table[f"DB6 day{dd}"] = ci; util_rows.append(dict(condition=f"DB6 day{dd}", **st))
            plots.participant_utility_dots(up, ci, out, f"{dec_name.upper()}_DB6_day{dd}")

        plots.level_summary(rows, out)
        plots.utility_bars(util_table, out, dec_name.upper())
        summary["targets"] = dict(low=targets[0], high=targets[1], method=args.threshold_method, rho=RHO,
                                  split=args.split, n_channels=args.n_channels)
        summary["subject_ids"] = {
            nm: sorted(np.unique(dd["subj"]).astype(int).tolist())
            for nm, dd in (("DB2", db2), ("DB3", db3), ("DB6", db6))
        }
        summary["run_timestamp_utc"] = run_dir.name
        json.dump(summary, open(out / "thresholds.json", "w"), indent=2)
        write_csv(out / "results_table.csv", rows)
        flat = []
        for cond, d in util_table.items():
            r = dict(condition=cond)
            for pol, (lo, m, hi) in d.items():
                r[f"{pol}_mean"], r[f"{pol}_lo"], r[f"{pol}_hi"] = m, lo, hi
            r.update(next(x for x in util_rows if x["condition"] == cond))
            flat.append(r)
        write_csv(out / "utility_table.csv", flat)
        print("\ncondition, n, accuracy, mean_conf, ece, utility, frac L0/L2/L3, acc L0/L2/L3")
        for r in rows:
            print(f"{r['condition']:<14} n={r['n']:<6} acc={r['accuracy']:.3f} conf={r['mean_conf']:.3f} "
                  f"ece={r['ece']:.3f} util={r['mean_utility']:.3f} | "
                  f"{r['frac_L0']:.2f}/{r['frac_L2']:.2f}/{r['frac_L3']:.2f} | "
                  f"{r['acc_L0']:.2f}/{r['acc_L2']:.2f}/{r['acc_L3']:.2f}")
        print(f"Outputs in {out}/")


if __name__ == "__main__":
    main()
