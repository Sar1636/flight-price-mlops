"""
Model drift detection script.
Run weekly via Azure ML scheduled pipeline or GitHub Actions cron.

Checks:
  1. Feature distribution drift (Kolmogorov-Smirnov test)
  2. Prediction distribution drift (Population Stability Index)
  3. Triggers retraining alert if drift exceeds threshold
"""

import os
import json
import logging
import numpy as np
import pandas as pd
from scipy import stats
from datetime import datetime, timedelta
from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── CONFIG ───────────────────────────────────────────────────
KS_THRESHOLD  = 0.1   # Kolmogorov-Smirnov statistic threshold
PSI_THRESHOLD = 0.2   # Population Stability Index threshold (0.2 = significant shift)
FEATURES = ["duration", "days_left"]  # Numeric features to monitor


def kolmogorov_smirnov_test(reference: np.ndarray, current: np.ndarray) -> dict:
    """
    Kolmogorov-Smirnov test compares two distributions.
    Returns statistic and p-value.
    Statistic > KS_THRESHOLD indicates significant drift.
    """
    statistic, p_value = stats.ks_2samp(reference, current)
    return {
        "statistic": round(float(statistic), 4),
        "p_value":   round(float(p_value), 4),
        "drifted":   statistic > KS_THRESHOLD,
    }


def population_stability_index(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """
    Population Stability Index measures how much a distribution has shifted.
    PSI < 0.1:  no significant change
    PSI 0.1-0.2: moderate change, monitor
    PSI > 0.2:  significant change, investigate / retrain
    """
    ref_counts, bin_edges = np.histogram(reference, bins=bins)
    cur_counts, _         = np.histogram(current, bins=bin_edges)

    ref_pct = (ref_counts + 1e-6) / (len(reference) + 1e-6)
    cur_pct = (cur_counts + 1e-6) / (len(current)   + 1e-6)

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return round(float(psi), 4)


def check_drift(reference_df: pd.DataFrame, current_df: pd.DataFrame) -> dict:
    """Run drift checks across all monitored features."""
    results = {"timestamp": datetime.utcnow().isoformat(), "features": {}, "overall_drift": False}

    for feature in FEATURES:
        if feature not in reference_df.columns or feature not in current_df.columns:
            continue

        ref = reference_df[feature].dropna().values
        cur = current_df[feature].dropna().values

        ks_result = kolmogorov_smirnov_test(ref, cur)
        psi       = population_stability_index(ref, cur)

        feature_drifted = ks_result["drifted"] or psi > PSI_THRESHOLD

        results["features"][feature] = {
            "ks_statistic":  ks_result["statistic"],
            "ks_p_value":    ks_result["p_value"],
            "psi":           psi,
            "drifted":       feature_drifted,
            "reference_mean": round(float(ref.mean()), 4),
            "current_mean":   round(float(cur.mean()), 4),
            "reference_std":  round(float(ref.std()), 4),
            "current_std":    round(float(cur.std()), 4),
        }

        if feature_drifted:
            results["overall_drift"] = True
            logger.warning(f"DRIFT DETECTED in '{feature}': KS={ks_result['statistic']}, PSI={psi}")
        else:
            logger.info(f"No drift in '{feature}': KS={ks_result['statistic']}, PSI={psi}")

    return results


def trigger_retraining_alert(drift_results: dict):
    """Log drift alert — in production, this would trigger an Azure DevOps pipeline."""
    alert = {
        "alert_type":   "MODEL_DRIFT_DETECTED",
        "timestamp":    drift_results["timestamp"],
        "drifted_features": [
            f for f, r in drift_results["features"].items() if r["drifted"]
        ],
        "action": "TRIGGER_RETRAINING",
        "details": drift_results,
    }
    logger.warning(f"ALERT: {json.dumps(alert, indent=2)}")

    # Write alert file for CI/CD to pick up
    with open("drift_alert.json", "w") as f:
        json.dump(alert, f, indent=2)

    print("::warning::Model drift detected — retraining recommended")


def main():
    logger.info("Starting drift detection...")

    # Load reference data (training distribution)
    ref_path = os.environ.get("REFERENCE_DATA_PATH", "data/Clean_Dataset.csv")
    cur_path = os.environ.get("CURRENT_DATA_PATH",   "data/Clean_Dataset.csv")

    reference_df = pd.read_csv(ref_path)
    current_df   = pd.read_csv(cur_path)

    # Simulate current data as a recent slice for demo
    # In production, current_df would come from prediction logs / feature store
    split_idx  = int(len(reference_df) * 0.8)
    reference_df = reference_df.iloc[:split_idx]
    current_df   = current_df.iloc[split_idx:]

    logger.info(f"Reference samples: {len(reference_df):,}")
    logger.info(f"Current samples:   {len(current_df):,}")

    drift_results = check_drift(reference_df, current_df)

    # Save report
    report_path = "drift_report.json"
    with open(report_path, "w") as f:
        json.dump(drift_results, f, indent=2)
    logger.info(f"Drift report saved to {report_path}")

    if drift_results["overall_drift"]:
        trigger_retraining_alert(drift_results)
        return 1  # Non-zero exit triggers retraining in CI/CD
    else:
        logger.info("No significant drift detected. Model is stable.")
        return 0


if __name__ == "__main__":
    exit(main())
