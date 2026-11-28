"""EMG grasp decoder: LDA (isotonic-calibrated) or RBF-SVM, returning calibrated class posteriors."""
from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC


class EMGDecoder:
    """
    Parameters
    ----------
    model_type   : "lda" or "svm"
    calibrate    : wrap the model in CalibratedClassifierCV (isotonic, 3-fold). Used for LDA.
    class_weight : passed to SVC (e.g. "balanced")
    C            : SVM regularisation (default 1.0, RBF kernel)

    Attributes
    ----------
    le : fitted LabelEncoder; le.classes_ are the class labels actually seen in training.
         predict_proba columns follow le.classes_ order.
    """

    def __init__(self, model_type="lda", calibrate=True, random_state=42,
                 class_weight=None, C=1.0, cv=3):
        self.model_type = model_type.lower()
        self.calibrate = calibrate
        self.random_state = random_state
        self.class_weight = class_weight
        self.C = C
        self.cv = cv
        self.le = LabelEncoder()
        self.model = None

    def _base(self):
        if self.model_type == "lda":
            # Use shrinkage LDA for high-dimensional EMG data (40 channels × 4 features = 160 dims).
            # Shrinkage regularises the covariance matrix, improving generalisation on small samples.
            return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        if self.model_type == "svm":
            return SVC(kernel="rbf", C=self.C, probability=True,
                       class_weight=self.class_weight, random_state=self.random_state)
        raise ValueError(f"unknown model_type {self.model_type!r} (use 'lda' or 'svm')")

    def fit(self, X, y):
        yi = self.le.fit_transform(y)
        base = self._base()
        if self.calibrate:
            min_cls = np.bincount(yi).min()
            cv = max(2, min(self.cv, int(min_cls)))
            self.model = CalibratedClassifierCV(base, method="isotonic", cv=cv)
        else:
            self.model = base
        self.model.fit(X, yi)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def predict(self, X):
        return self.le.inverse_transform(self.predict_proba(X).argmax(1))

    def confidence(self, X):
        return self.predict_proba(X).max(1)
