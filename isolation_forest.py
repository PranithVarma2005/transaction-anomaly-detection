"""
Isolation Forest Detector
Detects anomalies by isolating observations using random feature splits.
Works well on high-dimensional, unsupervised transaction data.
"""

import numpy as np
from sklearn.ensemble import IsolationForest
from models.base_model import BaseAnomalyDetector


class IsolationForestDetector(BaseAnomalyDetector):
    """
    Wraps sklearn IsolationForest with the BaseAnomalyDetector interface.

    Why Isolation Forest for payments?
    - Unsupervised: no labelled fraud data needed
    - Scales well to millions of transactions
    - Robust to multi-dimensional anomalies (amount + latency + retries)
    """

    def __init__(self, contamination: float = 0.03, n_estimators: int = 200, random_state: int = 42):
        super().__init__(name="IsolationForest")
        self.contamination = contamination
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )

    def fit(self, X: np.ndarray) -> "IsolationForestDetector":
        self.model.fit(X)
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before calling predict().")
        return self.model.predict(X)

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before calling score_samples().")
        return self.model.score_samples(X)
