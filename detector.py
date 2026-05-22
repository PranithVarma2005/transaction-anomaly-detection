"""
AnomalyDetectionPipeline
Orchestrates preprocessing + ensemble of detectors.
Plug-and-play: swap any model without touching other components.
"""

import numpy as np
import pandas as pd
from pipeline.preprocessor import TransactionPreprocessor
from models.base_model import BaseAnomalyDetector
from typing import List, Dict


class AnomalyDetectionPipeline:
    """
    Modular pipeline that chains:
      1. TransactionPreprocessor  →  feature engineering + scaling
      2. N detectors (any BaseAnomalyDetector)  →  anomaly scores
      3. Ensemble vote  →  final binary flag

    Adding a new detector requires zero changes to existing code —
    just pass it into the constructor. This mirrors Juspay's plug-and-play
    philosophy for self-healing payment operations.
    """

    def __init__(self, detectors: List[BaseAnomalyDetector], vote_threshold: float = 0.5):
        """
        Args:
            detectors:       List of BaseAnomalyDetector instances.
            vote_threshold:  Fraction of detectors that must flag to mark anomaly.
                             0.5 = majority vote.
        """
        self.detectors = detectors
        self.vote_threshold = vote_threshold
        self.preprocessor = TransactionPreprocessor()
        self.is_fitted = False

    def fit(self, df: pd.DataFrame) -> "AnomalyDetectionPipeline":
        """Fit preprocessor + all detectors on training data."""
        X = self.preprocessor.fit_transform(df)
        for detector in self.detectors:
            detector.fit(X)
        self.is_fitted = True
        print(f"Pipeline fitted with {len(self.detectors)} detector(s) on {len(df)} transactions.")
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run detection on new transactions.
        Returns the input DataFrame enriched with:
          - predicted_anomaly : bool
          - anomaly_score     : float (lower = more suspicious)
          - flagged_by        : list of detector names that voted anomaly
        """
        if not self.is_fitted:
            raise RuntimeError("Pipeline must be fitted before predict().")

        X = self.preprocessor.transform(df)
        results = df.copy()

        votes      = np.zeros(len(df), dtype=int)
        scores     = np.zeros(len(df), dtype=float)
        flagged_by: List[List[str]] = [[] for _ in range(len(df))]

        for detector in self.detectors:
            preds  = detector.predict(X)       # -1 or 1
            s      = detector.score_samples(X) # lower = more anomalous

            anomaly_mask = preds == -1
            votes += anomaly_mask.astype(int)
            scores += s

            for idx in np.where(anomaly_mask)[0]:
                flagged_by[idx].append(detector.name)

        # Normalise scores across detectors
        scores /= len(self.detectors)

        results["predicted_anomaly"] = (votes / len(self.detectors)) >= self.vote_threshold
        results["anomaly_score"]     = scores
        results["flagged_by"]        = [", ".join(f) if f else "none" for f in flagged_by]

        return results

    def fit_predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convenience: fit then predict on the same dataset."""
        return self.fit(df).predict(df)

    def detector_summary(self) -> Dict:
        return {d.name: repr(d) for d in self.detectors}
