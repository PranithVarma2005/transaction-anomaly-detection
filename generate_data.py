"""
Transaction Data Generator
Generates realistic synthetic payment transaction data with injected anomalies.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random


def generate_transactions(n_normal: int = 5000, n_anomalous: int = 150, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic payment transactions with realistic patterns.

    Normal transactions follow merchant-specific distributions.
    Anomalies simulate: fraud bursts, gateway failures, unusual amounts.
    """
    np.random.seed(seed)
    random.seed(seed)

    merchants = {
        "MRC_001": {"avg_amount": 850,  "std": 200,  "category": "e-commerce"},
        "MRC_002": {"avg_amount": 250,  "std": 80,   "category": "food"},
        "MRC_003": {"avg_amount": 4500, "std": 1200, "category": "travel"},
        "MRC_004": {"avg_amount": 120,  "std": 40,   "category": "utilities"},
        "MRC_005": {"avg_amount": 1800, "std": 600,  "category": "electronics"},
    }

    payment_methods = ["UPI", "Card", "Wallet", "NetBanking"]
    statuses = ["SUCCESS", "FAILED", "PENDING"]
    status_weights = [0.88, 0.08, 0.04]

    base_time = datetime(2024, 1, 1)
    records = []

    # --- Normal Transactions ---
    for i in range(n_normal):
        merchant_id = random.choice(list(merchants.keys()))
        m = merchants[merchant_id]

        amount = max(10, np.random.normal(m["avg_amount"], m["std"]))
        timestamp = base_time + timedelta(
            days=random.randint(0, 89),
            hours=random.randint(6, 23),
            minutes=random.randint(0, 59),
            seconds=random.randint(0, 59),
        )
        latency_ms = max(50, np.random.normal(320, 80))
        retry_count = np.random.choice([0, 1, 2], p=[0.90, 0.08, 0.02])

        records.append({
            "txn_id":        f"TXN{100000 + i}",
            "timestamp":     timestamp,
            "merchant_id":   merchant_id,
            "category":      m["category"],
            "amount":        round(amount, 2),
            "payment_method": random.choice(payment_methods),
            "status":        np.random.choice(statuses, p=status_weights),
            "latency_ms":    round(latency_ms, 1),
            "retry_count":   int(retry_count),
            "is_anomaly":    False,
            "anomaly_type":  None,
        })

    # --- Anomalous Transactions ---
    anomaly_types = {
        "amount_spike":    int(n_anomalous * 0.35),
        "latency_spike":   int(n_anomalous * 0.30),
        "failure_burst":   int(n_anomalous * 0.20),
        "rapid_retries":   int(n_anomalous * 0.15),
    }

    txn_counter = n_normal
    for anomaly_type, count in anomaly_types.items():
        for _ in range(count):
            merchant_id = random.choice(list(merchants.keys()))
            m = merchants[merchant_id]

            timestamp = base_time + timedelta(
                days=random.randint(0, 89),
                hours=random.randint(0, 23),
                minutes=random.randint(0, 59),
            )

            if anomaly_type == "amount_spike":
                amount = np.random.uniform(m["avg_amount"] * 5, m["avg_amount"] * 15)
                latency_ms = max(50, np.random.normal(320, 80))
                retry_count = 0
                status = "SUCCESS"

            elif anomaly_type == "latency_spike":
                amount = max(10, np.random.normal(m["avg_amount"], m["std"]))
                latency_ms = np.random.uniform(3000, 9000)
                retry_count = np.random.choice([1, 2, 3])
                status = np.random.choice(["FAILED", "PENDING"], p=[0.6, 0.4])

            elif anomaly_type == "failure_burst":
                amount = max(10, np.random.normal(m["avg_amount"], m["std"]))
                latency_ms = np.random.uniform(800, 2500)
                retry_count = np.random.choice([1, 2])
                status = "FAILED"

            else:  # rapid_retries
                amount = max(10, np.random.normal(m["avg_amount"], m["std"]))
                latency_ms = np.random.uniform(500, 1500)
                retry_count = np.random.choice([4, 5, 6])
                status = np.random.choice(["FAILED", "SUCCESS"], p=[0.7, 0.3])

            records.append({
                "txn_id":        f"TXN{100000 + txn_counter}",
                "timestamp":     timestamp,
                "merchant_id":   merchant_id,
                "category":      m["category"],
                "amount":        round(amount, 2),
                "payment_method": random.choice(payment_methods),
                "status":        status,
                "latency_ms":    round(latency_ms, 1),
                "retry_count":   int(retry_count),
                "is_anomaly":    True,
                "anomaly_type":  anomaly_type,
            })
            txn_counter += 1

    df = pd.DataFrame(records).sort_values("timestamp").reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = generate_transactions()
    df.to_csv("data/transactions.csv", index=False)
    print(f"Generated {len(df)} transactions  |  Anomalies: {df['is_anomaly'].sum()}")
    print(df.head())
