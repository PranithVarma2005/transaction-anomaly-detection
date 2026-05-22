"""
Visualizer
Produces diagnostic charts for anomaly detection results.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report, confusion_matrix, precision_recall_curve,
    roc_curve, auc, ConfusionMatrixDisplay
)


PALETTE = {
    "normal":  "#4A90D9",
    "anomaly": "#E84040",
    "accent":  "#F5A623",
    "bg":      "#F8F9FA",
    "grid":    "#E0E0E0",
}


def _style_ax(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(PALETTE["bg"])
    ax.grid(color=PALETTE["grid"], linestyle="--", linewidth=0.6, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if title:  ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    if xlabel: ax.set_xlabel(xlabel, fontsize=9)
    if ylabel: ax.set_ylabel(ylabel, fontsize=9)


def plot_full_report(results: pd.DataFrame, save_path: str = "outputs/report.png"):
    """
    6-panel diagnostic dashboard:
      1. Anomaly Score Distribution
      2. Amount vs Latency scatter
      3. Anomaly count per merchant
      4. Confusion Matrix
      5. Precision-Recall Curve
      6. ROC Curve
    """
    fig = plt.figure(figsize=(18, 12), facecolor="white")
    fig.suptitle("Transaction Anomaly Detection — Diagnostic Report", fontsize=15, fontweight="bold", y=0.98)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)

    normal   = results[results["predicted_anomaly"] == False]
    detected = results[results["predicted_anomaly"] == True]

    # --- 1. Score Distribution ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.hist(normal["anomaly_score"],   bins=50, color=PALETTE["normal"],  alpha=0.75, label="Normal",   density=True)
    ax1.hist(detected["anomaly_score"], bins=30, color=PALETTE["anomaly"], alpha=0.85, label="Anomaly",  density=True)
    _style_ax(ax1, "Anomaly Score Distribution", "Score (lower = more anomalous)", "Density")
    ax1.legend(fontsize=8)

    # --- 2. Amount vs Latency Scatter ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.scatter(normal["latency_ms"],   np.log1p(normal["amount"]),   s=6,  color=PALETTE["normal"],  alpha=0.35, label="Normal")
    ax2.scatter(detected["latency_ms"], np.log1p(detected["amount"]), s=25, color=PALETTE["anomaly"], alpha=0.9,  label="Anomaly", marker="x", linewidths=1.5)
    _style_ax(ax2, "Amount vs Latency", "Latency (ms)", "log(Amount + 1)")
    ax2.legend(fontsize=8)

    # --- 3. Anomalies per Merchant ---
    ax3 = fig.add_subplot(gs[0, 2])
    merchant_counts = detected["merchant_id"].value_counts()
    bars = ax3.bar(merchant_counts.index, merchant_counts.values, color=PALETTE["accent"], edgecolor="white", linewidth=0.8)
    for bar, val in zip(bars, merchant_counts.values):
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, str(val),
                 ha="center", va="bottom", fontsize=8, fontweight="bold")
    _style_ax(ax3, "Anomalies per Merchant", "Merchant ID", "Count")

    # --- 4. Confusion Matrix (if ground truth available) ---
    ax4 = fig.add_subplot(gs[1, 0])
    if "is_anomaly" in results.columns:
        y_true = results["is_anomaly"].astype(int).values
        y_pred = results["predicted_anomaly"].astype(int).values
        cm = confusion_matrix(y_true, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal", "Anomaly"])
        disp.plot(ax=ax4, colorbar=False, cmap="Blues")
        ax4.set_title("Confusion Matrix", fontsize=11, fontweight="bold", pad=8)
        ax4.grid(False)

    # --- 5. Precision-Recall Curve ---
    ax5 = fig.add_subplot(gs[1, 1])
    if "is_anomaly" in results.columns:
        y_true  = results["is_anomaly"].astype(int).values
        y_score = -results["anomaly_score"].values   # higher = more anomalous
        prec, rec, _ = precision_recall_curve(y_true, y_score)
        pr_auc = auc(rec, prec)
        ax5.plot(rec, prec, color=PALETTE["anomaly"], linewidth=2, label=f"AUC = {pr_auc:.3f}")
        ax5.axhline(y=results["is_anomaly"].mean(), color="gray", linestyle="--", linewidth=1, label="Baseline")
        _style_ax(ax5, "Precision-Recall Curve", "Recall", "Precision")
        ax5.legend(fontsize=8)
        ax5.set_xlim([0, 1]); ax5.set_ylim([0, 1.05])

    # --- 6. ROC Curve ---
    ax6 = fig.add_subplot(gs[1, 2])
    if "is_anomaly" in results.columns:
        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = auc(fpr, tpr)
        ax6.plot(fpr, tpr, color=PALETTE["normal"], linewidth=2, label=f"AUC = {roc_auc:.3f}")
        ax6.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1, label="Random")
        _style_ax(ax6, "ROC Curve", "False Positive Rate", "True Positive Rate")
        ax6.legend(fontsize=8)
        ax6.set_xlim([0, 1]); ax6.set_ylim([0, 1.05])

    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved report chart → {save_path}")


def plot_time_series(results: pd.DataFrame, save_path: str = "outputs/timeseries.png"):
    """Anomaly overlay on transaction volume time series."""
    results = results.copy()
    results["date"] = pd.to_datetime(results["timestamp"]).dt.date

    daily_total   = results.groupby("date").size().rename("total")
    daily_anomaly = results[results["predicted_anomaly"]].groupby("date").size().rename("anomalies")
    ts = pd.concat([daily_total, daily_anomaly], axis=1).fillna(0)

    fig, ax = plt.subplots(figsize=(14, 4), facecolor="white")
    ax.fill_between(range(len(ts)), ts["total"],    color=PALETTE["normal"],  alpha=0.3, label="Total txns")
    ax.fill_between(range(len(ts)), ts["anomalies"],color=PALETTE["anomaly"], alpha=0.7, label="Anomalies")
    ax.set_xticks(range(0, len(ts), 7))
    ax.set_xticklabels([str(d) for d in ts.index[::7]], rotation=30, fontsize=7)
    _style_ax(ax, "Daily Transaction Volume with Anomaly Overlay", "Date", "Count")
    ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved time series chart → {save_path}")
