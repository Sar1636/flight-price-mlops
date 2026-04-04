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
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

KS_THRESHOLD = 0.1
PSI_THRESHOLD = 0.2
FEATURES = ["duration", "days_left"]


def kolmogorov_smirnov_test(reference, current):
    """
    Kolmogorov-Smirnov test compares two distributions.
    Statistic > KS_THRESHOLD indicates significant drift.
    """
    statistic, p_value = stats.ks_2samp(reference, current)
    return {
        "statistic": round(float(statistic), 4),
        "p_value": round(float(p_value), 4),
        "drifted": statistic > KS_THRESHOLD,
    }


def population_stability_index(reference, current, bins=10):
    """
    Population Stability Index measures distribution shift.
    PSI < 0.1: stable. 0.1-0.2: monitor. > 0.2: retrain.
    """
    ref_counts, bin_edges = np.histogram(reference, bins=bins)
    cur_counts, _ = np.histogram(current, bins=bin_edges)

    ref_pct = (ref_counts + 1e-6) / (len(reference) + 1e-6)
    cur_pct = (cur_counts + 1e-6) / (len(current) + 1e-6)

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return round(float(psi), 4)


def check_drift(reference_df, current_df):
    results = {
        "timestamp": datetime.utcnow().isoformat(),
        "features": {},
        "overall_drift": False,
    }

    for feature in FEATURES:
        if feature not in reference_df.columns or feature not in current_df.columns:
            continue

        ref = reference_df[feature].dropna().values
        cur = current_df[feature].dropna().values

        ks_result = kolmogorov_smirnov_test(ref, cur)
        psi = population_stability_index(ref, cur)
        feature_drifted = ks_result["drifted"] or psi > PSI_THRESHOLD

        results["features"][feature] = {
            "ks_statistic": ks_result["statistic"],
            "ks_p_value": ks_result["p_value"],
            "psi": psi,
            "drifted": feature_drifted,
            "reference_mean": round(float(ref.mean()), 4),
            "current_mean": round(float(cur.mean()), 4),
            "reference_std": round(float(ref.std()), 4),
            "current_std": round(float(cur.std()), 4),
        }

        if feature_drifted:
            results["overall_drift"] = True
            logger.warning(
                "DRIFT DETECTED in '%s': KS=%.4f, PSI=%.4f",
                feature, ks_result["statistic"], psi,
            )
        else:
            logger.info(
                "No drift in '%s': KS=%.4f, PSI=%.4f",
                feature, ks_result["statistic"], psi,
            )

    return results


def trigger_retraining_alert(drift_results):
    alert = {
        "alert_type": "MODEL_DRIFT_DETECTED",
        "timestamp": drift_results["timestamp"],
        "drifted_features": [
            f for f, r in drift_results["features"].items() if r["drifted"]
        ],
        "action": "TRIGGER_RETRAINING",
        "details": drift_results,
    }
    logger.warning("ALERT: %s", json.dumps(alert, indent=2))

    with open("drift_alert.json", "w") as f:
        json.dump(alert, f, indent=2)

    print("::warning::Model drift detected - retraining recommended")


def main():
    logger.info("Starting drift detection...")

    ref_path = os.environ.get("REFERENCE_DATA_PATH", "data/Clean_Dataset.csv")
    cur_path = os.environ.get("CURRENT_DATA_PATH", "data/Clean_Dataset.csv")

    reference_df = pd.read_csv(ref_path)
    current_df = pd.read_csv(cur_path)

    split_idx = int(len(reference_df) * 0.8)
    reference_df = reference_df.iloc[:split_idx]
    current_df = current_df.iloc[split_idx:]

    logger.info("Reference samples: %d", len(reference_df))
    logger.info("Current samples:   %d", len(current_df))

    drift_results = check_drift(reference_df, current_df)

    report_path = "drift_report.json"
    with open(report_path, "w") as f:
        json.dump(drift_results, f, indent=2)
    logger.info("Drift report saved to %s", report_path)

    if drift_results["overall_drift"]:
        trigger_retraining_alert(drift_results)
        return 1

    logger.info("No significant drift detected. Model is stable.")
    return 0


if __name__ == "__main__":
    exit(main())
