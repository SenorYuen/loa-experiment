#!/usr/bin/env python3
"""
End-to-end LoA experiment on NinaPro DB2 / DB3 / DB6 (10 participants each).

  python run_experiment.py --data-dir data --out-dir results/final --n-channels 6

Pipeline
  1. Window (200 ms), Hudgins features, Power/Lateral/Hook labels.
  2. DB2 (default --split loso): leave-one-subject-out. For every held-out participant, train on the others
     (minus --n-cal-subjects calibration participants), fit tau_low / tau_high on the calibration
     participants' calibration curve, and test on the held-out participant (never used for thresholds).
     --split subject / rep give the single-split variants.
  3. DB3 amputees: DB2 models + DB2 thresholds, no retraining (generalization check). In LOSO mode DB3
     participant s is scored with the fold whose held-out DB2 participant is s.
  4. DB6: train on first session, calibrate on the next, test on later days (electrode shift / drift).
  5. LOA policy vs 4 baselines. The unassisted user is NOT an oracle: with probability
     --user-error-rate the user's own action is wrong (cost --user-wrong-cost). The same user draws feed
     LOA (at L0), the user-only baseline and the blend baseline, so comparisons are paired.
     A sweep over --user-error-rates is reported.
  6. STATISTICS ARE PARTICIPANT-LEVEL: one mean utility per participant, bootstrap CI over participants,
     paired Wilcoxon signed-rank and paired effect size d_z across participants.
  7. Stress tests (channel dropout, amplitude scaling) on the DB2 held-out data, averaged over folds.
Outputs under --out-dir/<decoder>/: PNGs, results_table.csv, utility_table.csv,
participant_utilities.csv, thresholds.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

from src import plots
from src.calibration import ece, threshold_for
from src.data_loader import K, CLASS_NAMES, concat, extract_zips, load_db, subset  # noqa: F401
from src.decoder import EMGDecoder
from src.metrics import (participant_stats, run_autonomy_only, run_blend, run_oracle, run_user_only)
from src.policy import LOAPolicy

SEED = 42
RHO = 0.70
LEVELS = {0: "L0", 2: "L2", 3: "L3"}
METHODS = ["LOA policy", "User-only", "Autonomy-only", "Oracle", "Blend (a=c)"]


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



def _fin(x):
    return float(x) if np.isfinite(x) else None


# ── Folds ────────────────────────────────────────────────────────────────────
def make_folds(d, mode, n_test, n_cal):
    subs = [int(v) for v in sorted(np.unique(d["subj"]))]
    if mode == "rep":
        sel = lambda reps: np.isin(d["rep"], reps)
        return [dict(name="rep", tr=subset(d, sel([1, 3, 4])), ca=subset(d, sel([2, 5])),
                     te=subset(d, sel([6])), db3=None)]
    if mode == "subject":
        te_s, ca_s = subs[-n_test:], subs[-(n_test + n_cal):-n_test]
        tr_s = subs[:-(n_test + n_cal)]
        print(f"  DB2 subject split: train={tr_s} cal={ca_s} test={te_s}")
        pick = lambda ss: subset(d, np.isin(d["subj"], ss))
        return [dict(name="subject", tr=pick(tr_s), ca=pick(ca_s), te=pick(te_s), db3=None)]
    folds = []
    for i, s in enumerate(subs):                 # leave-one-subject-out
        ca_s = [subs[(i + 1 + j) % len(subs)] for j in range(n_cal)]
        tr_s = [x for x in subs if x != s and x not in ca_s]
        pick = lambda ss: subset(d, np.isin(d["subj"], ss))
        folds.append(dict(name=f"loso_s{s}", tr=pick(tr_s), ca=pick(ca_s), te=pick([s]), db3=[s]))
    print(f"  DB2 LOSO: {len(folds)} folds, {len(subs) - 1 - n_cal} train / {n_cal} calibration participants each")
    return folds


# ── Evaluation helpers ───────────────────────────────────────────────────────
def window_utils(policy, conf, pred, y, e, cost_uw, seed):
    """Per-window utility for LOA + four baselines. One shared set of user-error draws (paired)."""
    user_ok = np.random.default_rng(seed).random(len(y)) >= e
    r = np.clip(np.random.default_rng(seed + 1).normal(0.72, 0.08, len(conf)), 0, 1)
    log = policy.simulate(conf, pred, y, r, user_correct=user_ok)
    runs = {"LOA policy": log,
            "User-only": run_user_only(y, user_correct=user_ok, cost_wrong=cost_uw),
            "Autonomy-only": run_autonomy_only(pred, y),
            "Oracle": run_oracle(y),
            "Blend (a=c)": run_blend(conf, pred, y, user_correct=user_ok, cost_user_wrong=cost_uw, seed=seed)}
    return {k: np.array([x.utility for x in v]) for k, v in runs.items()}, np.array([x.level for x in log])


def evaluate(model, policy, d, rates, cost_uw, seed):
    proba, pred, conf = model.score(d["X"])
    y = d["y"]
    rec = dict(proba=proba, pred=pred, conf=conf, ok=pred == y, y=y, subj=d["subj"], util={})
    for e in rates:
        rec["util"][e], lv = window_utils(policy, conf, pred, y, e, cost_uw, seed)
    rec["levels"] = lv
    return rec


def cat(recs):
    out = {k: np.concatenate([r[k] for r in recs]) for k in recs[0] if k != "util"}
    out["util"] = {e: {m: np.concatenate([r["util"][e][m] for r in recs]) for m in recs[0]["util"][e]}
                   for e in recs[0]["util"]}
    return out


def sel(rec, mask):
    out = {k: v[mask] for k, v in rec.items() if k != "util"}
    out["util"] = {e: {m: v[mask] for m, v in u.items()} for e, u in rec["util"].items()}
    return out


def per_subject(rec, e):
    subs = np.unique(rec["subj"])
    return {m: np.array([v[rec["subj"] == s].mean() for s in subs]) for m, v in rec["util"][e].items()}, subs


def condition_row(name, rec, e):
    ok, conf, lv = rec["ok"], rec["conf"], rec["levels"]
    row = dict(condition=name, n=len(ok), n_subjects=len(np.unique(rec["subj"])), accuracy=float(ok.mean()),
               mean_conf=float(conf.mean()), ece=ece(conf, ok),
               mean_utility=float(rec["util"][e]["LOA policy"].mean()))
    for l, nm in LEVELS.items():
        row[f"frac_{nm}"] = float((lv == l).mean())
        row[f"acc_{nm}"] = float(ok[lv == l].mean()) if (lv == l).any() else np.nan
    return row


def fit_thresholds(tag, model, cal, targets, method):
    _, pred, conf = model.score(cal["X"])
    ok = pred == cal["y"]
    lo = threshold_for(conf, ok, targets[0], method)
    hi = max(threshold_for(conf, ok, targets[1], method), lo)
    print(f"[{tag}] tau_low={lo:.3f} (target {targets[0]:.0%})  tau_high={hi:.3f} (target {targets[1]:.0%})")
    if not (np.isfinite(lo) and np.isfinite(hi)):
        print(f"[{tag}] WARNING: target accuracy never reached on calibration split -> level unreachable.")
    return lo, hi, conf, ok


def condition_plots(tag, d, rec, cal, taus, targets, out, full=True):
    y = d["y"]
    plots.confusion(y, rec["pred"], out, tag)
    plots.calibration_curve(rec["conf"], rec["ok"], taus, targets, out, f"{tag}_test_split")
    plots.confidence_timeline(d, rec["conf"], rec["ok"], rec["levels"], taus[0], taus[1], out, tag)
    if not full:
        return
    plots.per_class_prf(y, rec["pred"], out, tag)
    plots.roc_ovr(y, rec["proba"], out, tag)
    if cal is not None:
        plots.calibration_curve(cal[0], cal[1], taus, targets, out, f"{tag}_calibration_split")
    plots.confidence_hist(rec["conf"], rec["ok"], taus, out, tag)
    plots.accuracy_vs_threshold(rec["conf"], rec["ok"], taus, targets, out, tag)
    plots.risk_coverage(rec["conf"], rec["ok"], taus, out, tag)
    plots.per_class_reliability(y, rec["proba"], out, tag)


def stress_tests(model, d, policy, e, cost_uw, seed, n_reps=3):
    C = d["X"].shape[1] // 5
    X, y = d["X"], d["y"]
    user_ok = np.random.default_rng(seed).random(len(y)) >= e
    r = np.clip(np.random.default_rng(seed + 1).normal(0.72, 0.08, len(y)), 0, 1)
    user_u = float(np.mean([x.utility for x in run_user_only(y, user_correct=user_ok, cost_wrong=cost_uw)]))

    def loa_u(Xp):
        _, pred, conf = model.score(Xp)
        return float(np.mean([x.utility for x in policy.simulate(conf, pred, y, r, user_correct=user_ok)]))

    n_drops = list(range(0, C // 2 + 1))
    loa_drop = []
    for nd in n_drops:
        vals = []
        for rep in range(n_reps if nd else 1):
            Xp = X.copy()
            for ch in np.random.default_rng(seed + 10 * nd + rep).choice(C, nd, replace=False):
                Xp[:, [j * C + ch for j in range(5)]] = 0.0
            vals.append(loa_u(Xp))
        loa_drop.append(float(np.mean(vals)))
    scales = [1.0, 0.75, 0.5, 0.25]
    loa_amp = []
    for s in scales:
        Xp = X.copy()
        for j in (0, 1, 2):                      # MAV, RMS, WL scale with amplitude
            Xp[:, j * C:(j + 1) * C] *= s
        loa_amp.append(loa_u(Xp))
    return dict(n_drops=n_drops, loa_drop=loa_drop, scales=scales, loa_amp=loa_amp, user_u=user_u)


def summarize_stress(stress, out, e):
    A = lambda k: np.array([s[k] for s in stress])
    user_u = float(A("user_u").mean())
    n_drops, scales = stress[0]["n_drops"], stress[0]["scales"]
    ld, la = A("loa_drop"), A("loa_amp")
    plots.stress_curve(n_drops, ld.mean(0), [user_u] * len(n_drops), f"Channels dropped (of {2 * n_drops[-1]})",
                       f"Stress A: channel dropout (user error {e:.0%})", out, "STRESS_A_dropout", loa_sd=ld.std(0))
    plots.stress_curve(scales, la.mean(0), [user_u] * len(scales), "EMG amplitude scale (1.0 = none)",
                       f"Stress B: amplitude scaling (user error {e:.0%})", out, "STRESS_B_amplitude",
                       invert=True, loa_sd=la.std(0))
    first_below = lambda xs, ys: next((x for x, v in zip(xs, ys) if v < user_u), None)
    return dict(user_error_rate=e, n_folds=len(stress), user_only_utility=user_u,
                dropout={int(a): float(b) for a, b in zip(n_drops, ld.mean(0))},
                amplitude={str(a): float(b) for a, b in zip(scales, la.mean(0))},
                dropout_breakeven=first_below(n_drops, ld.mean(0)),
                amplitude_breakeven=first_below(scales, la.mean(0)))


def inspect(root, subjects):
    from src.data_loader import find_files, load_mat, LABEL_MAP
    for db in ("DB2", "DB3", "DB6"):
        print(f"\n=== {db} ===")
        for s_ in subjects:
            fl = find_files(db, s_, root)
            print(f"subject {s_}: {len(fl)} file(s)" + (f" e.g. {fl[0][0]}" if fl else "  <-- NOT FOUND"))
        fl = find_files(db, subjects[0], root)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data", help="folder holding DB2_s1, DB6_s1_a, s1_0 (DB3) ... folders")
    ap.add_argument("--db6-map", default=None, help='override DB6 grasp->class map, e.g. "1:0,4:0,2:1,5:2" (0 Power,1 Lateral,2 Hook)')
    ap.add_argument("--inspect", action="store_true", help="list files + label counts found, then exit")
    ap.add_argument("--out-dir", default="results/final")
    ap.add_argument("--n-subjects", type=int, default=10)
    ap.add_argument("--n-channels", type=int, default=None, help="use first N channels (methods draft says 6)")
    ap.add_argument("--split", choices=["loso", "subject", "rep"], default="loso")
    ap.add_argument("--n-test-subjects", type=int, default=2, help="--split subject only")
    ap.add_argument("--n-cal-subjects", type=int, default=2)
    ap.add_argument("--target-low", type=float, default=0.60)
    ap.add_argument("--target-high", type=float, default=0.85)
    ap.add_argument("--threshold-method", choices=["cumulative", "bin"], default="cumulative")
    ap.add_argument("--decoders", default="svm,lda")
    ap.add_argument("--l2-catch", type=float, default=0.5,
                    help="prob. the user catches/overrides a wrong L2 pre-shape (assumption; 0 = old cost model)")
    ap.add_argument("--no-r-gate-l2", action="store_true", help="do NOT require r>=rho at L2 (old c-only L2 rule)")
    ap.add_argument("--max-train", type=int, default=9000)
    ap.add_argument("--user-error-rates", default="0,0.05,0.1,0.2,0.3",
                    help="sweep of the unassisted user's per-window error probability (0 = old oracle user)")
    ap.add_argument("--primary-user-error", type=float, default=0.10, help="rate used for main figures/tables")
    ap.add_argument("--user-wrong-cost", type=float, default=-1.0, help="utility of a wrong USER action")
    args = ap.parse_args()

    rates = sorted({float(v) for v in args.user_error_rates.split(",")} | {args.primary_user_error})
    E = args.primary_user_error
    cuw = args.user_wrong_cost
    subjects = list(range(1, args.n_subjects + 1))
    if args.db6_map:
        from src.data_loader import LABEL_MAP
        LABEL_MAP["DB6"] = {int(a): int(b) for a, b in (kv.split(":") for kv in args.db6_map.split(","))}
    extract_zips(args.data_dir, Path(args.data_dir) / "extracted")   # only does anything if .zip files exist
    if args.inspect:
        inspect(args.data_dir, subjects)
        return
    print("Loading DB2");  db2 = load_db("DB2", args.data_dir, subjects, args.n_channels)
    print("Loading DB3");  db3 = load_db("DB3", args.data_dir, subjects, args.n_channels)
    if not args.db6_map:
        from src.data_loader import ensure_db6_map
        ensure_db6_map(args.data_dir, subjects)
    print("Loading DB6");  db6 = load_db("DB6", args.data_dir, subjects, args.n_channels)
    for nm, dd in (("DB2", db2), ("DB3", db3), ("DB6", db6)):
        cnt = {CLASS_NAMES[c]: int((dd["y"] == c).sum()) for c in range(K)}
        print(f"{nm} windows per class: {cnt}")
        if sum(v > 0 for v in cnt.values()) < K:
            raise SystemExit(f"{nm}: fewer than {K} classes found after label mapping. Run --inspect and fix "
                             f"LABEL_MAP in src/data_loader.py (or use --db6-map for DB6).")
    folds = make_folds(db2, args.split, args.n_test_subjects, args.n_cal_subjects)
    day6 = (db6["sess"] - 1) // 2 + 1
    base = db6["sess"].min()
    first = db6["sess"] == base
    if (db6["sess"] == base + 1).any():
        tr6, ca6 = subset(db6, first), subset(db6, db6["sess"] == base + 1)
    else:
        half = np.median(db6["rep"][first])
        tr6 = subset(db6, first & (db6["rep"] <= half)); ca6 = subset(db6, first & (db6["rep"] > half))
    base_day = day6[first][0]
    print(f"DB6 sessions found: {[int(v) for v in np.unique(db6['sess'])]}; train/cal from day {base_day}, test = later days")
    targets = (args.target_low, args.target_high)

    for dec_name in args.decoders.split(","):
        out = Path(args.out_dir) / dec_name
        out.mkdir(parents=True, exist_ok=True)
        print(f"\n===== decoder: {dec_name.upper()} (split={args.split}, primary user error={E:.0%}) =====")

        # ── DB2 folds (+ DB3 transfer scored with each fold's model/thresholds) ──
        te_parts, te_recs, d3_parts, d3_recs, cal_c, cal_k, tl, th, stress, fold_info = [], [], [], [], [], [], [], [], [], []
        for fi, f in enumerate(folds):
            m = Fitted(dec_name, f["tr"]["X"], f["tr"]["y"], args.max_train)
            lo, hi, cc, ck = fit_thresholds(f"DB2:{f['name']}", m, f["ca"], targets, args.threshold_method)
            pol = LOAPolicy(tau_low=lo, tau_high=hi, rho=RHO, cost_user_wrong=cuw,
                         r_gate_l2=not args.no_r_gate_l2, l2_catch=args.l2_catch)
            sd = SEED + 1000 * fi
            te_recs.append(evaluate(m, pol, f["te"], rates, cuw, sd)); te_parts.append(f["te"])
            cal_c.append(cc); cal_k.append(ck); tl.append(lo); th.append(hi)
            fold_info.append(dict(fold=f["name"], tau_low=_fin(lo), tau_high=_fin(hi)))
            stress.append(stress_tests(m, f["te"], pol, E, cuw, sd))
            d3 = db3 if f["db3"] is None else subset(db3, np.isin(db3["subj"], f["db3"]))
            if len(d3["y"]):
                d3_recs.append(evaluate(m, pol, d3, rates, cuw, sd + 500)); d3_parts.append(d3)
        rec2, d2 = cat(te_recs), concat(te_parts)
        rec3, d3all = cat(d3_recs), concat(d3_parts)
        taus2 = [float(np.median(tl)), float(np.median(th))]
        condition_plots("DB2", d2, rec2, (np.concatenate(cal_c), np.concatenate(cal_k)), taus2, targets, out)
        condition_plots("DB3_transfer", d3all, rec3, None, taus2, targets, out, full=False)

        # ── DB6 (day-1 train/cal, later days test) ──
        m6 = Fitted(dec_name, tr6["X"], tr6["y"], args.max_train)
        lo6, hi6, cc6, ck6 = fit_thresholds("DB6", m6, ca6, targets, args.threshold_method)
        pol6 = LOAPolicy(tau_low=lo6, tau_high=hi6, rho=RHO, cost_user_wrong=cuw,
                          r_gate_l2=not args.no_r_gate_l2, l2_catch=args.l2_catch)
        later = day6 > base_day
        te6 = subset(db6, later)
        rec6 = evaluate(m6, pol6, te6, rates, cuw, SEED + 7000)
        condition_plots("DB6", te6, rec6, (cc6, ck6), [lo6, hi6], targets, out)
        conds = {"DB2 test": rec2, "DB3 transfer": rec3, "DB6 test": rec6}
        for dd in sorted(set(day6[later])):
            conds[f"DB6 day{dd}"] = sel(rec6, day6[later] == dd)

        # ── Tables / participant-level statistics ──
        rows = [condition_row(c, r, E) for c, r in conds.items()]
        plots.level_summary(rows, out)
        util_rows, long_rows, sweep, bars, breakeven = [], [], {}, {}, {}
        for c, r in conds.items():
            for e in rates:
                ps, subs = per_subject(r, e)
                ci, st = participant_stats(ps)
                row = dict(condition=c, user_error_rate=e)
                for pol_name, (lo_, mu, hi_) in ci.items():
                    row[f"{pol_name}_mean"], row[f"{pol_name}_lo"], row[f"{pol_name}_hi"] = mu, lo_, hi_
                util_rows.append({**row, **st})
                for pol_name, v in ps.items():
                    for s_, val in zip(subs, v):
                        long_rows.append(dict(condition=c, user_error_rate=e, subject=int(s_), method=pol_name, utility=float(val)))
                if c != "DB6 test":
                    sweep.setdefault(c, {p: [] for p in METHODS})
                    for p in METHODS:
                        sweep[c][p].append(ci[p])
                if e == E and c != "DB6 test":
                    bars[c] = ci
            ok_rates = [e for e in rates
                        if next(x for x in util_rows if x["condition"] == c and x["user_error_rate"] == e)["mean_diff_vs_user"] >= 0]
            breakeven[c] = min(ok_rates) if ok_rates else None
        plots.utility_bars(bars, out, dec_name.upper())
        plots.user_error_sweep({c: {p: v for p, v in d.items()} for c, d in sweep.items()}, rates, out, dec_name.upper())

        summary = dict(DB2=dict(tau_low_median=_fin(taus2[0]), tau_high_median=_fin(taus2[1]), folds=fold_info),
                       DB6=dict(tau_low=_fin(lo6), tau_high=_fin(hi6)),
                       stress=summarize_stress(stress, out, E),
                       lowest_user_error_where_LOA_ge_user_only=breakeven,
                       targets=dict(low=targets[0], high=targets[1], method=args.threshold_method, rho=RHO,
                                    split=args.split, n_channels=args.n_channels, user_error_rates=rates,
                                    primary_user_error=E, user_wrong_cost=cuw,
                                    r_gate_l2=not args.no_r_gate_l2, l2_catch=args.l2_catch))
        json.dump(summary, open(out / "thresholds.json", "w"), indent=2)
        write_csv(out / "results_table.csv", rows)
        write_csv(out / "utility_table.csv", util_rows)
        write_csv(out / "participant_utilities.csv", long_rows)

        print("\nWindow-level descriptives (pooled):")
        print("condition, n, participants, accuracy, mean_conf, ece, frac L0/L2/L3, acc L0/L2/L3")
        for r in rows:
            print(f"{r['condition']:<14} n={r['n']:<6} P={r['n_subjects']:<3} acc={r['accuracy']:.3f} conf={r['mean_conf']:.3f} "
                  f"ece={r['ece']:.3f} | {r['frac_L0']:.2f}/{r['frac_L2']:.2f}/{r['frac_L3']:.2f} | "
                  f"{r['acc_L0']:.2f}/{r['acc_L2']:.2f}/{r['acc_L3']:.2f}")
        print(f"\nParticipant-level utility at user error {E:.0%} (mean [95% CI over participants]; paired vs LOA):")
        for x in (u for u in util_rows if u["user_error_rate"] == E):
            print(f"{x['condition']:<14} P={x['n_subjects']:<3} LOA {x['LOA policy_mean']:.3f} [{x['LOA policy_lo']:.3f},{x['LOA policy_hi']:.3f}] | "
                  f"user {x['User-only_mean']:.3f} (dz={x['dz_vs_user']:.2f}, p={x['p_vs_user']:.3g}) | "
                  f"auton {x['Autonomy-only_mean']:.3f} (dz={x['dz_vs_autonomy']:.2f}, p={x['p_vs_autonomy']:.3g}) | "
                  f"blend {x['Blend (a=c)_mean']:.3f} (dz={x['dz_vs_blend']:.2f}, p={x['p_vs_blend']:.3g})")
        print(f"Lowest user error rate at which LOA >= user-only: {breakeven}")
        print(f"Outputs in {out}/")


if __name__ == "__main__":
    main()
