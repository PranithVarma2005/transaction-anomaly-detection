"""
Transaction Anomaly Detection System
=====================================
Entry point — runs the full detection pipeline end-to-end.

Usage:
    python main.py

Pipeline:
    1. Generate synthetic transaction data
    2. Preprocess & engineer features
    3. Run ensemble detection (IsolationForest + StatisticalThreshold)
    4. Generate & save structured alerts
    5. Produce diagnostic visualisations
    6. Print classification report
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import numpy as np
from sklearn.metrics import classification_report

from data.generate_data import generate_transactions
from models.isolation_forest import IsolationForestDetector
from models.statistical_threshold import StatisticalThresholdDetector
from pipeline.detector import AnomalyDetectionPipeline
from alerts.alert_generator import generate_alerts, save_alerts, print_alert_summary
from utils.visualizer import plot_full_report, plot_time_series


def main():
    print("\n" + "=" * 60)
    print("  TRANSACTION ANOMALY DETECTION SYSTEM")
    print("  Juspay — Intelligent Payment Operations")
    print("=" * 60 + "\n")

    # ── 1. Data ──────────────────────────────────────────────────
    print("[ 1/5 ] Generating transaction data...")
    df = generate_transactions(n_normal=5000, n_anomalous=150)
    df.to_csv("data/transactions.csv", index=False)
    print(f"        Total: {len(df):,} transactions  |  "
          f"True anomalies: {df['is_anomaly'].sum()} "
          f"({df['is_anomaly'].mean()*100:.1f}%)\n")

    # ── 2. Pipeline ───────────────────────────────────────────────
    print("[ 2/5 ] Building plug-and-play ensemble pipeline...")
    pipeline = AnomalyDetectionPipeline(
        detectors=[
            IsolationForestDetector(contamination=0.04, n_estimators=200),
            StatisticalThresholdDetector(z_threshold=3.2),
        ],
        vote_threshold=0.5,   # majority vote
    )

    # ── 3. Fit & Predict ──────────────────────────────────────────
    print("\n[ 3/5 ] Running detection...\n")
    results = pipeline.fit_predict(df)

    n_flagged = results["predicted_anomaly"].sum()
    print(f"\n        Flagged: {n_flagged} transactions as anomalous\n")

    # ── 4. Evaluation ─────────────────────────────────────────────
    print("[ 4/5 ] Evaluation metrics (vs ground truth):")
    print("-" * 55)
    y_true = results["is_anomaly"].astype(int)
    y_pred = results["predicted_anomaly"].astype(int)
    print(classification_report(y_true, y_pred, target_names=["Normal", "Anomaly"], digits=3))

    # ── 5. Alerts ─────────────────────────────────────────────────
    print("[ 5/5 ] Generating alerts...")
    alerts = generate_alerts(results)
    save_alerts(alerts, "outputs/alerts.json")
    print_alert_summary(alerts)

    # ── Visualisations ────────────────────────────────────────────
    print("  Generating visualisations...")
    plot_full_report(results,  save_path="outputs/report.png")
    plot_time_series(results,  save_path="outputs/timeseries.png")

    results.to_csv("outputs/results.csv", index=False)
    print(f"\n  Saved results → outputs/results.csv")
    print("\n  Done.\n")


if __name__ == "__main__":
    main()
