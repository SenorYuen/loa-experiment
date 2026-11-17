"""
EMG feature extraction.

Reference: Hudgins, Parker & Scott (1993). "A new strategy for multifunction
myoelectric control." IEEE Trans. Biomed. Eng., 40(1), 82-94.
"""

import numpy as np


# ── Time-domain feature extraction ───────────────────────────────────────────

def _mav(x: np.ndarray) -> float:
    """Mean absolute value."""
    return float(np.mean(np.abs(x)))


def _zc(x: np.ndarray, threshold: float = 1e-5) -> float:
    """Zero-crossing count (with dead-band to suppress noise)."""
    return float(np.sum(
        (x[:-1] * x[1:] < 0) & (np.abs(x[:-1] - x[1:]) >= threshold)
    ))


def _ssc(x: np.ndarray, threshold: float = 1e-5) -> float:
    """Slope sign change count."""
    diff_prev = x[1:-1] - x[:-2]
    diff_next = x[1:-1] - x[2:]
    return float(np.sum(
        (diff_prev * diff_next > 0) & (np.abs(diff_prev) >= threshold)
    ))


def _wl(x: np.ndarray) -> float:
    """Waveform length."""
    return float(np.sum(np.abs(np.diff(x))))


def extract_td_features(window: np.ndarray) -> np.ndarray:
    """
    Extract 4 TD features (MAV, ZC, SSC, WL) per channel.

    Parameters
    ----------
    window : (n_samples, n_channels) EMG array

    Returns
    -------
    features : (4 * n_channels,) float array
    """
    n_channels = window.shape[1]
    feats = []
    for ch in range(n_channels):
        x = window[:, ch].astype(float)
        feats.extend([_mav(x), _zc(x), _ssc(x), _wl(x)])
    return np.array(feats, dtype=float)


# ── Windowing ─────────────────────────────────────────────────────────────────

def segment_emg(
    emg: np.ndarray,
    labels: np.ndarray,
    window_ms: int = 200,
    overlap_ms: int = 100,
    fs: int = 2000,
    exclude_rest: bool = True,
) -> tuple:
    """
    Slide a window over the EMG signal and extract TD features per window.

    Parameters
    ----------
    emg        : (N, n_channels) raw EMG
    labels     : (N,) integer class labels (0 = rest)
    window_ms  : window duration in milliseconds
    overlap_ms : overlap between consecutive windows in milliseconds
    fs         : sampling frequency in Hz
    exclude_rest : if True, discard windows whose majority label is 0

    Returns
    -------
    X : (n_windows, n_features) feature matrix
    y : (n_windows,)            integer class label per window
    """
    win_len = int(window_ms * fs / 1000)
    step    = int((window_ms - overlap_ms) * fs / 1000)

    X, y = [], []
    n_samples = emg.shape[0]

    for start in range(0, n_samples - win_len + 1, step):
        end = start + win_len
        window        = emg[start:end]
        window_labels = labels[start:end]

        # Majority-vote label for the window
        values, counts = np.unique(window_labels, return_counts=True)
        majority = int(values[np.argmax(counts)])

        if exclude_rest and majority == 0:
            continue

        X.append(extract_td_features(window))
        y.append(majority)

    return np.array(X, dtype=float), np.array(y, dtype=int)
