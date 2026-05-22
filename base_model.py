"""
Base Anomaly Detector
Abstract interface — all models must implement this contract.
Enables plug-and-play model swapping in the pipeline.
"""

from abc import ABC, abstractmethod
import pandas as pd
import numpy as np


class BaseAnomalyDetector(ABC):
    """
    Abstract base class for all anomaly detection models.
    Enforces a common interface so any model can be dropped into the pipeline.
    """

    def __init__(self, name: str):
        self.name = name
        self.is_fitted = False

    @abstractmethod
    def fit(self, X: np.ndarray) -> "BaseAnomalyDetector":
        """Train the detector on normal transaction data."""
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return 1 for normal, -1 for anomaly (sklearn convention)."""
        pass

    @abstractmethod
    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Return anomaly scores — lower = more anomalous."""
        pass

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Convenience method: fit then predict."""
        return self.fit(X).predict(X)

    def __repr__(self):
        status = "fitted" if self.is_fitted else "not fitted"
        return f"{self.__class__.__name__}(name='{self.name}', status={status})"
