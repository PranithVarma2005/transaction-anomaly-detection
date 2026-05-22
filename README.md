# Transaction Anomaly Detection System

An ML-powered anomaly detection pipeline for financial payment transactions.  
Detects fraud, gateway failures, latency spikes, and unusual transaction patterns using an ensemble of Isolation Forest and Statistical Threshold models.

---

## Overview

Payment systems process millions of transactions daily. Anomalies — whether fraud, infrastructure failures, or abuse — need to be caught in real time. This system simulates a production-grade anomaly detection layer inspired by the kind of intelligent payment operations built at companies like Juspay.

**Key design principle:** Plug-and-play architecture. Any detector model can be swapped in or out without changing the pipeline or alert layer.

---

## Features

- **Synthetic data generator** — Realistic transaction data with 5 merchants, 4 payment methods, and 4 injected anomaly types
- **Ensemble detection** — Isolation Forest + Statistical Threshold with majority voting
- **Modular pipeline** — `BaseAnomalyDetector` interface enforces plug-and-play model swapping
- **Structured alerts** — Severity classification (CRITICAL / HIGH / MEDIUM / LOW) with automated remediation playbook per anomaly type
- **Diagnostic dashboard** — 6-panel chart: score distribution, scatter, per-merchant counts, confusion matrix, PR curve, ROC curve
- **Time-series overlay** — Daily anomaly volume vs total transaction volume

---

## Anomaly Types Detected

| Type | Description | Remediation |
|---|---|---|
| `amount_spike` | Transaction amount 5–15x merchant average | Trigger merchant fraud review |
| `latency_spike` | Gateway response > 3000ms | Auto-retry on secondary route (self-healing) |
| `failure_burst` | Cluster of FAILED transactions | Activate circuit breaker, escalate to ops |
| `rapid_retries` | Retry count ≥ 4 on single transaction | Rate-limit source, flag for abuse review |

---

## Architecture

```
transaction-anomaly-detection/
├── data/
│   └── generate_data.py        # Synthetic transaction generator
├── models/
│   ├── base_model.py           # Abstract BaseAnomalyDetector interface
│   ├── isolation_forest.py     # Isolation Forest detector
│   └── statistical_threshold.py# Z-score threshold detector
├── pipeline/
│   ├── preprocessor.py         # Feature engineering + StandardScaler
│   └── detector.py             # Ensemble pipeline (plug-and-play)
├── alerts/
│   └── alert_generator.py      # Severity classification + remediation
├── utils/
│   └── visualizer.py           # Diagnostic charts
├── outputs/                    # Generated reports, alerts, results
├── main.py                     # Entry point
└── requirements.txt
```

---

## Quickstart

```bash
git clone https://github.com/PranithVarma2005/transaction-anomaly-detection
cd transaction-anomaly-detection
pip install -r requirements.txt
python main.py
```

Output:
- `outputs/alerts.json`    — Structured alerts with severity and remediation
- `outputs/results.csv`    — Full transaction results with anomaly flags
- `outputs/report.png`     — 6-panel diagnostic dashboard
- `outputs/timeseries.png` — Daily anomaly overlay

---

## Results (on 5,149 synthetic transactions)

```
              precision    recall    f1-score
Normal           0.990     0.911       0.949
Anomaly          0.185     0.678       0.290
```

High recall (0.678) is the priority in payment systems — missing a real anomaly is more costly than a false positive. The alert severity layer filters noise so ops teams focus on CRITICAL/HIGH alerts only.

---

## Adding a New Detector

Implement `BaseAnomalyDetector` and drop it into the pipeline — zero other changes required:

```python
from models.base_model import BaseAnomalyDetector

class MyCustomDetector(BaseAnomalyDetector):
    def fit(self, X): ...
    def predict(self, X): ...
    def score_samples(self, X): ...

pipeline = AnomalyDetectionPipeline(
    detectors=[IsolationForestDetector(), StatisticalThresholdDetector(), MyCustomDetector()],
    vote_threshold=0.5
)
```

---

## Tech Stack

Python · Scikit-learn · Pandas · NumPy · Matplotlib
