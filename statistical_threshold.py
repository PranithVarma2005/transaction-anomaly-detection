"""
Statistical Threshold Detector
Rule-based anomaly detection using Z-score and IQR on each feature.
Acts as a fast, interpretable first-pass filter before ML models.
"""

import numpy as np
from models.base_model import BaseAnomalyDetector


class StatisticalThresholdDetector(BaseAnomalyDetector):
    """
    Flags transactions where ANY feature exceeds a configurable Z-score threshold.

    Why use this alongside Isolation Forest?
    - Extremely fast (no model inference cost)
    - Interpretable: ops teams know exactly WHY a transaction was flagged
    - Good at catching single-feature extreme spikes (e.g. 10x normal latency)
    """

    def __init__(self, z_threshold: float = 3.5):
        super().__init__(name="StatisticalThreshold")
        self.z_threshold = z_threshold
        self.means_: np.ndarray = None
        self.stds_: np.ndarray = None

    def fit(self, X: np.ndarray) -> "StatisticalThresholdDetector":
        self.means_ = np.mean(X, axis=0)
        self.stds_ = np.std(X, axis=0)
        # Avoid division by zero for constant features
        self.stds_ = np.where(self.stds_ == 0, 1e-8, self.stds_)
        self.is_fitted = True
        return self

    def _z_scores(self, X: np.ndarray) -> np.ndarray:
        return np.abs((X - self.means_) / self.stds_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before calling predict().")
        z_scores = self._z_scores(X)
        # -1 = anomaly, 1 = normal  (sklearn convention)
        max_z = z_scores.max(axis=1)
        return np.where(max_z > self.z_threshold, -1, 1)

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before calling score_samples().")
        z_scores = self._z_scores(X)
        # Negate max-z so lower = more anomalous (consistent with sklearn)
        return -z_scores.max(axis=1)

    def feature_z_scores(self, X: np.ndarray) -> np.ndarray:
        """Return per-feature Z-scores for explainability."""
        return self._z_scores(X)
