"""
EMG decoder: LDA and SVM with calibrated confidence posteriors.

Confidence c = max posterior probability over grasp classes, used as
the LOA level-transition signal (see policy.py).
"""

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import LabelEncoder


class EMGDecoder:
    """
    Wrapper around LDA or SVM that exposes per-window confidence.

    Parameters
    ----------
    model_type : 'lda' | 'svm'
    calibrate  : whether to apply isotonic calibration (recommended for LDA)
    random_state : for reproducibility
    """

    def __init__(
        self,
        model_type: str = "lda",
        calibrate: bool = True,
        random_state: int = 42,
    ):
        self.model_type   = model_type
        self.calibrate    = calibrate
        self.random_state = random_state
        self.le           = LabelEncoder()
        self._fitted      = False

        if model_type == "lda":
            base = LinearDiscriminantAnalysis()
        elif model_type == "svm":
            base = SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                probability=True,
                random_state=random_state,
            )
        else:
            raise ValueError(f"Unknown model_type '{model_type}'. Use 'lda' or 'svm'.")

        if calibrate:
            self.clf = CalibratedClassifierCV(base, cv=3, method="isotonic")
        else:
            self.clf = base

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray) -> "EMGDecoder":
        y_enc = self.le.fit_transform(y)
        self.clf.fit(X, y_enc)
        self._fitted = True
        return self

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return (n_windows, n_classes) posterior matrix."""
        self._check_fitted()
        return self.clf.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predicted class label (original encoding) per window."""
        self._check_fitted()
        enc = np.argmax(self.predict_proba(X), axis=1)
        return self.le.inverse_transform(enc)

    def confidence(self, X: np.ndarray) -> np.ndarray:
        """
        Return scalar confidence c = max posterior per window.

        This is the signal fed to the LOA policy.
        Shape: (n_windows,)
        """
        return np.max(self.predict_proba(X), axis=1)

    # ── Calibration helper ────────────────────────────────────────────────────

    def calibration_data(
        self, X: np.ndarray, y_true: np.ndarray, n_bins: int = 10
    ) -> tuple:
        """
        Bin windows by confidence and compute observed accuracy per bin.

        Returns
        -------
        bin_centres  : (n_bins,) midpoints of confidence bins
        bin_accuracy : (n_bins,) fraction of correct predictions per bin
        bin_counts   : (n_bins,) number of windows per bin
        """
        c    = self.confidence(X)
        pred = self.predict(X)
        correct = (pred == y_true).astype(float)

        edges = np.linspace(0, 1, n_bins + 1)
        centres, accuracies, counts = [], [], []

        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (c >= lo) & (c < hi)
            if mask.sum() == 0:
                continue
            centres.append((lo + hi) / 2)
            accuracies.append(correct[mask].mean())
            counts.append(int(mask.sum()))

        return np.array(centres), np.array(accuracies), np.array(counts)

    def _check_fitted(self):
        if not self._fitted:
            raise RuntimeError("Call .fit() before predicting.")
