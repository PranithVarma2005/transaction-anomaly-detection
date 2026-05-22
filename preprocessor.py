"""
Transaction Preprocessor
Cleans, engineers features, and scales transaction data for anomaly detection models.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder


class TransactionPreprocessor:
    """
    Transforms raw transaction DataFrames into model-ready feature matrices.

    Features engineered:
    - amount_log          : log-scaled amount (handles skew)
    - latency_ms          : raw latency
    - retry_count         : retry signal
    - is_failed           : binary failure flag
    - hour_of_day         : time-of-day pattern
    - payment_method_enc  : encoded payment method
    """

    FEATURE_COLS = [
        "amount_log",
        "latency_ms",
        "retry_count",
        "is_failed",
        "hour_of_day",
        "payment_method_enc",
    ]

    def __init__(self):
        self.scaler = StandardScaler()
        self.payment_encoder = LabelEncoder()
        self.is_fitted = False

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["amount_log"]         = np.log1p(df["amount"])
        df["is_failed"]          = (df["status"] == "FAILED").astype(int)
        df["hour_of_day"]        = pd.to_datetime(df["timestamp"]).dt.hour
        df["payment_method_enc"] = self.payment_encoder.fit_transform(df["payment_method"]) \
                                   if not self.is_fitted \
                                   else self.payment_encoder.transform(df["payment_method"])
        return df

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        df_feat = self._engineer_features(df)
        X = df_feat[self.FEATURE_COLS].values
        X_scaled = self.scaler.fit_transform(X)
        self.is_fitted = True
        return X_scaled

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fit before transform().")
        df_feat = self._engineer_features(df)
        X = df_feat[self.FEATURE_COLS].values
        return self.scaler.transform(X)

    @property
    def feature_names(self):
        return self.FEATURE_COLS
