"""
Alert Generator
Converts raw anomaly detections into structured, actionable alerts.
Simulates the self-healing alert dispatch layer in a production payment system.
"""

import pandas as pd
from datetime import datetime
from typing import List, Dict
import json


SEVERITY_THRESHOLDS = {
    "CRITICAL": -4.0,    # Bottom 10% — extreme outliers
    "HIGH":     -2.5,    # Top quartile of anomalies
    "MEDIUM":   -2.0,    # Mid-range anomalies
    "LOW":      float("inf"),
}

REMEDIATION_PLAYBOOK = {
    "amount_spike":   "Trigger merchant fraud review. Hold transaction for manual approval if > 3x avg.",
    "latency_spike":  "Check gateway health. Auto-retry on secondary payment route (self-healing).",
    "failure_burst":  "Escalate to ops. Possible downstream gateway outage. Activate circuit breaker.",
    "rapid_retries":  "Rate-limit transaction source. Flag for bot/abuse review.",
    "unknown":        "Log for manual triage. No automated action taken.",
}


def classify_severity(score: float) -> str:
    for severity, threshold in SEVERITY_THRESHOLDS.items():
        if score < threshold:
            return severity
    return "LOW"


def generate_alerts(results: pd.DataFrame) -> List[Dict]:
    """
    Generate structured alerts for all predicted anomalies.

    Each alert includes:
    - Alert ID, timestamp, merchant, amount
    - Severity level
    - Detectors that flagged it
    - Suggested automated remediation action
    """
    anomalies = results[results["predicted_anomaly"] == True].copy()
    alerts = []

    for i, (_, row) in enumerate(anomalies.iterrows()):
        severity = classify_severity(row["anomaly_score"])

        # Guess anomaly type from data patterns for remediation hint
        if row["amount"] > 10000:
            atype = "amount_spike"
        elif row["latency_ms"] > 2000:
            atype = "latency_spike"
        elif row.get("status") == "FAILED":
            atype = "failure_burst"
        elif row["retry_count"] >= 4:
            atype = "rapid_retries"
        else:
            atype = "unknown"

        alert = {
            "alert_id":    f"ALT{20000 + i:05d}",
            "generated_at": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"),
            "txn_id":       row["txn_id"],
            "merchant_id":  row["merchant_id"],
            "amount":       row["amount"],
            "latency_ms":   row["latency_ms"],
            "retry_count":  row["retry_count"],
            "status":       row["status"],
            "anomaly_score": round(row["anomaly_score"], 4),
            "severity":     severity,
            "flagged_by":   row["flagged_by"],
            "anomaly_type": atype,
            "remediation":  REMEDIATION_PLAYBOOK[atype],
        }
        alerts.append(alert)

    # Sort by severity then score
    severity_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
    alerts.sort(key=lambda a: (severity_order[a["severity"]], a["anomaly_score"]))
    return alerts


def save_alerts(alerts: List[Dict], path: str = "outputs/alerts.json"):
    with open(path, "w") as f:
        json.dump(alerts, f, indent=2)
    print(f"Saved {len(alerts)} alerts → {path}")


def print_alert_summary(alerts: List[Dict]):
    counts = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0}
    for a in alerts:
        counts[a["severity"]] += 1

    print("\n" + "=" * 55)
    print("  ALERT SUMMARY")
    print("=" * 55)
    for sev, count in counts.items():
        bar = "█" * count
        print(f"  {sev:<10}  {bar}  ({count})")
    print(f"\n  Total alerts: {len(alerts)}")
    print("=" * 55)

    print("\n  Top 5 Critical/High Alerts:")
    print("  " + "-" * 50)
    for a in alerts[:5]:
        print(f"  [{a['severity']}] {a['txn_id']} | {a['merchant_id']} | "
              f"₹{a['amount']:>10,.2f} | {a['latency_ms']}ms | {a['anomaly_type']}")
    print()
