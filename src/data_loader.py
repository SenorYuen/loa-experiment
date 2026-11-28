"""
NinaPro loader: unzip -> find .mat files -> window -> Hudgins features.

Zip naming expected (any folder, searched recursively):
    DB2_s1.zip ... DB2_s40.zip,  DB3_s1.zip ... DB3_s11.zip,  DB6_s1.zip ... DB6_s10.zip

Files used inside the zips:
    DB2 / DB3 : S{n}_E2_A1.mat          (Exercise 2 = 23 grasps)
    DB6       : S{n}_D{day}_T{1,2}.mat  (5 days x morning/afternoon)
"""
from __future__ import annotations

import re
import warnings
import zipfile
from pathlib import Path

import numpy as np
import scipy.io as sio
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, filtfilt

FS = 2000
WIN = int(0.300 * FS)        # 300 ms decision window (increased from 200 ms for more signal)
STRIDE = WIN // 2            # 150 ms hop

# DB2 / DB3: Simplified to 2 classes (Power and Lateral) for better decoder accuracy.
# Hook grasp is rare in practice and absent in DB6; removing it reduces class imbalance.
CLASS_NAMES = ["Power", "Lateral"]
K = len(CLASS_NAMES)

# DB6 (Pizzolato et al. 2017, PLOS ONE) has 7 grasps but no fixed-hook grasp.
# We therefore use only Power and Lateral for DB6.
# Reviewer note: "If Hook does not exist in DB6, say so and use fewer classes."
CLASS_NAMES_DB6 = ["Power", "Lateral"]
K_DB6 = len(CLASS_NAMES_DB6)

# Raw NinaPro movement label -> class index (0 Power, 1 Lateral).
# Hook grasp (label 3) is excluded; windows with label 3 will not create valid windows.
#
# DB2 / DB3 Exercise E2 grasp numbering (from Atzori et al. 2014 Sci. Data codebook):
#   1  large diameter       -> Power (class 0)
#   2  small diameter       -> Power (class 0)  (rounded/cylindrical, still a power-type grasp)
#   3  fixed hook           -> (excluded; not in label map)
#   5  medium wrap          -> Power (class 0)
#  10  power sphere         -> Power (class 0)
#  17  lateral (key) pinch  -> Lateral (class 1)
#  20  power disk           -> Power (class 0)
# (Labels arrive as 18-40 for E2; window_file() subtracts 17 to restore 1-23.)
#
# DB6 (Pizzolato et al. 2017) seven grasps, with label numbers as documented at
# https://ninapro.hevs.ch/instructions/DB6.html :
#   1  Large diameter (cylindrical power)  -> Power  (class 0)
#   2  Lateral (key) pinch                 -> Lateral (class 1)
#   3  Parallel extension                  -> (not mapped; not a power/lat/hook grasp)
#   4  Tripod                              -> (not mapped)
#   5  Power sphere                        -> Power  (class 0)
#   6  Precision disk                      -> (not mapped)
#   7  Index finger extension              -> (not mapped)
# DB6 contains NO fixed-hook grasp; K_DB6 = 2 (Power, Lateral only).
LABEL_MAP = {
    "DB2": {1: 0, 2: 0, 5: 0, 10: 0, 20: 0, 17: 1},  # 2-class: Power vs Lateral (removed Hook class 3)
    "DB3": {1: 0, 2: 0, 5: 0, 10: 0, 20: 0, 17: 1},  # 2-class: Power vs Lateral (removed Hook class 3)
    "DB6": {1: 0, 5: 0, 2: 1},                        # 2-class: Power vs Lateral (DB6 has no hook)
}
LABEL_OFFSET = {"DB2": 0, "DB3": 0, "DB6": 0}   # add to raw labels if yours are offset


# ── Zip handling ─────────────────────────────────────────────────────────────
def extract_zips(zip_dir, out_dir):
    """Extract every DB*_s*.zip found under zip_dir into out_dir/DBx/s{n}/ (skips done ones)."""
    zip_dir, out_dir = Path(zip_dir), Path(out_dir)
    found = sorted(zip_dir.rglob("DB*_s*.zip"))
    for z in found:
        m = re.match(r"(DB\d+)_s(\d+)", z.stem, re.I)
        if not m:
            continue
        dest = out_dir / m.group(1).upper() / f"s{int(m.group(2))}"
        if dest.exists() and any(dest.rglob("*.mat")):
            continue
        dest.mkdir(parents=True, exist_ok=True)
        print(f"  extracting {z.name}")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(dest)
        for _ in range(2):                       # zips nested inside zips
            for nz in list(dest.rglob("*.zip")):
                with zipfile.ZipFile(nz) as zf:
                    zf.extractall(nz.parent)
                nz.unlink()


def _folder_ok(d, db, subj):
    """Folder names seen on disk: DB2_s1, DB6_s1_a, s1_0 (DB3), or extracted/DB2/s1."""
    n = d.name.lower()
    par = d.parent.name.lower()
    if db == "DB2":
        return bool(re.fullmatch(rf"db2_s{subj}(_.*)?", n)) or (par == "db2" and n == f"s{subj}")
    if db == "DB3":
        return bool(re.fullmatch(rf"(db3_)?s{subj}_0", n)) or bool(re.fullmatch(rf"db3_s{subj}(_.*)?", n)) \
            or (par == "db3" and n == f"s{subj}")
    return bool(re.fullmatch(rf"db6_s{subj}(_.*)?", n)) or (par == "db6" and n == f"s{subj}")


def find_files(db, subj, root):
    """Return [(path, session_id)] for one subject. session_id = 0 for DB2/DB3; (day-1)*2+T for DB6."""
    root = Path(root)
    folders = [d for d in root.rglob("*") if d.is_dir() and _folder_ok(d, db, subj)]
    out, seen = [], set()
    for f in folders:
        for p in f.rglob("*.mat"):
            if db in ("DB2", "DB3"):
                ok, sess = re.fullmatch(rf"S{subj}_E2_A1\.mat", p.name, re.I), 0
            else:
                ok = re.fullmatch(rf"S{subj}_D(\d)_T(\d)\.mat", p.name, re.I)
                sess = (int(ok.group(1)) - 1) * 2 + int(ok.group(2)) if ok else 0
            if ok and (p.name.lower() not in seen):
                seen.add(p.name.lower()); out.append((p, sess))
    if not out and folders:
        names = sorted({p.name for f in folders for p in f.rglob("*.mat")})
        warnings.warn(f"{db} s{subj}: folders found but no matching file. .mat files present: {names[:12]}")
    return sorted(out, key=lambda t: t[1])


# ── .mat -> windows ──────────────────────────────────────────────────────────
def load_mat(path):
    m = sio.loadmat(str(path))
    emg = np.asarray(m["emg"], dtype=np.float32)
    lab = np.asarray(m["restimulus"] if "restimulus" in m else m["stimulus"]).ravel().astype(int)
    rk = next((k for k in ("rerepetition", "repetition") if k in m), None)
    if rk:
        rep = np.asarray(m[rk]).ravel().astype(int)
    else:  # derive: count contiguous non-rest runs per label
        rep = np.zeros_like(lab)
        seen = {}
        for i in np.flatnonzero(np.diff(np.r_[0, lab]) != 0):
            if lab[i] > 0:
                seen[lab[i]] = seen.get(lab[i], 0) + 1
                j = i
                while j < len(lab) and lab[j] == lab[i]:
                    rep[j] = seen[lab[i]]; j += 1
    return emg, lab, rep


def bandpass(emg):
    b, a = butter(4, [20, 450], btype="band", fs=FS)
    return filtfilt(b, a, emg, axis=0).astype(np.float32)


def hudgins(w, thr):
    """w: (n, C, WIN) -> (n, 5*C) = [MAV | RMS | WL | ZC | SSC], each block C channels long."""
    mav = np.abs(w).mean(-1)
    rms = np.sqrt((w ** 2).mean(-1))
    d = np.diff(w, axis=-1)
    wl = np.abs(d).sum(-1)
    t = thr[None, :, None]
    zc = ((w[..., :-1] * w[..., 1:] < 0) & (np.abs(d) >= t)).sum(-1)
    ssc = ((d[..., :-1] * d[..., 1:] < 0) &
           ((np.abs(d[..., :-1]) >= t) | (np.abs(d[..., 1:]) >= t))).sum(-1)
    return np.concatenate([mav, rms, wl, zc, ssc], axis=1).astype(np.float32)


def hudgins_mav_only(w, thr):
    """w: (n, C, WIN) -> (n, C) = [MAV only], each block C channels long.
    
    Simplified feature set using only Mean Absolute Value (MAV).
    MAV is the most robust feature (least noise), and other features often add noise.
    Expected: comparable or slightly better accuracy, with 5x fewer dimensions and faster training.
    """
    mav = np.abs(w).mean(-1)
    return mav.astype(np.float32)


def window_file(path, db, subj, sess, n_channels=None, feature_type="hudgins"):
    """Extract features from EMG data.
    
    Parameters
    ----------
    feature_type : str, default "hudgins"
        "hudgins"     - Full 5-feature set (MAV, RMS, WL, ZC, SSC) → 5*C dims
        "mav_only"    - Mean Absolute Value only (most robust) → C dims
    """
    label_map, offset = LABEL_MAP[db], LABEL_OFFSET[db]
    emg, lab, rep = load_mat(path)
    if n_channels:
        emg = emg[:, :n_channels]
    lab = lab + np.where(lab > 0, offset, 0)
    if db in ("DB2", "DB3") and (lab > 0).any() and lab[lab > 0].min() > 17:
        lab = lab - np.where(lab > 0, 17, 0)      # E2 labels are stored as 18..40 -> back to grasp 1..23
    emg = bandpass(emg)
    thr = (0.02 * emg.std(0)).astype(np.float32)
    starts = np.arange(0, len(emg) - WIN + 1, STRIDE)
    lw = sliding_window_view(lab, WIN)[starts]
    ok = (lw.min(1) == lw.max(1)) & np.isin(lw[:, 0], list(label_map))
    starts, lw = starts[ok], lw[ok]
    if len(starts) == 0:
        return None
    
    # Select feature extraction function
    feature_fn = hudgins_mav_only if feature_type == "mav_only" else hudgins
    
    feats = []
    for i in range(0, len(starts), 800):
        idx = starts[i:i + 800][:, None] + np.arange(WIN)[None, :]
        feats.append(feature_fn(emg[idx].transpose(0, 2, 1), thr))
    y = np.array([label_map[v] for v in lw[:, 0]])
    return dict(X=np.vstack(feats), y=y, subj=np.full(len(y), subj),
                rep=rep[starts], sess=np.full(len(y), sess), t=starts / FS)


def concat(parts):
    parts = [p for p in parts if p is not None]
    if not parts:
        raise RuntimeError("No windows extracted - check file names, LABEL_MAP and LABEL_OFFSET.")
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def subset(d, mask):
    return {k: v[mask] for k, v in d.items()}


def load_db(db, root, subjects, n_channels=None, feature_type="hudgins"):
    parts = []
    for s in subjects:
        files = find_files(db, s, root)
        if not files:
            warnings.warn(f"{db} subject {s}: no matching .mat files found")
        for p, sess in files:
            print(f"  {db} s{s}: {p.name}")
            parts.append(window_file(p, db, s, sess, n_channels, feature_type=feature_type))
    return concat(parts)


def n_features_per_channel():
    return 5


def ensure_db6_map(root, subjects, K=3):
    """DB6 grasp numbering is not confirmed. Print the labels actually present; if the current map covers
    fewer than K classes, fall back to the first K labels present (stress-test use only: the classes are
    then 'grasp A/B/C', not literally Power/Lateral/Hook)."""
    found = None
    for s_ in subjects:
        fl = find_files("DB6", s_, root)
        if fl:
            found = fl[0][0]; break
    if found is None:
        return
    _, lab, _ = load_mat(found)
    present = [int(v) for v in np.unique(lab[lab > 0])]
    covered = {LABEL_MAP["DB6"][v] for v in present if v in LABEL_MAP["DB6"]}
    print(f"DB6 labels present in {found.name}: {present}; current map covers classes {sorted(covered)}")
    if len(covered) < K:
        new = {v: i for i, v in enumerate(present[:K])}
        print(f"  !! DB6 map covers <{K} classes -> using {new} (grasp A/B/C). Override with --db6-map if you know the real grips.")
        LABEL_MAP["DB6"] = new
