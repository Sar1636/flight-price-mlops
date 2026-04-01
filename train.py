"""
Flight price prediction model training with MLflow tracking.
Run locally: python train.py
Run on Azure ML: python azure_train.py
"""

import os
import joblib
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


# ── CONSTANTS ────────────────────────────────────────────────
FEATURES = [
    "airline", "source_city", "destination_city",
    "departure_time", "arrival_time", "stops",
    "class", "duration", "days_left"
]
TARGET = "price"
CATEGORICAL = [
    "airline", "source_city", "destination_city",
    "departure_time", "arrival_time", "stops", "class"
]
MODEL_DIR = "model"
DATA_PATH = os.environ.get("DATA_PATH", "data/Clean_Dataset.csv")


# ── PREPROCESSING ─────────────────────────────────────────────
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Encode categorical columns
    le = LabelEncoder()
    for col in CATEGORICAL:
        if col in df.columns:
            df[col] = le.fit_transform(df[col].astype(str))

    # Ensure numeric types
    df["duration"] = pd.to_numeric(df["duration"], errors="coerce").fillna(0)
    df["days_left"] = pd.to_numeric(df["days_left"], errors="coerce").fillna(0)

    return df


# ── TRAINING ─────────────────────────────────────────────────
def train():
    mlflow.set_experiment("flight-price-prediction")

    with mlflow.start_run() as run:
        print(f"MLflow run ID: {run.info.run_id}")

        # Load data
        print(f"Loading data from {DATA_PATH}...")
        df = pd.read_csv(DATA_PATH)
        print(f"  Rows: {len(df):,}  Columns: {df.columns.tolist()}")

        # Preprocess
        df = preprocess(df)
        X = df[FEATURES]
        y = df[TARGET]

        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        print(f"  Train: {len(X_train):,}  Test: {len(X_test):,}")

        # Hyperparameters
        params = {
            "n_estimators":    300,
            "max_depth":       6,
            "learning_rate":   0.05,
            "min_samples_split": 5,
            "subsample":       0.8,
            "random_state":    42,
        }
        mlflow.log_params(params)

        # Train
        print("Training Gradient Boosting Regressor...")
        model = GradientBoostingRegressor(**params)
        model.fit(X_train, y_train)

        # Evaluate
        preds = model.predict(X_test)
        mae   = mean_absolute_error(y_test, preds)
        rmse  = np.sqrt(mean_squared_error(y_test, preds))
        r2    = r2_score(y_test, preds)
        mape  = np.mean(np.abs((y_test - preds) / (y_test + 1e-9))) * 100

        metrics = {"mae": mae, "rmse": rmse, "r2": r2, "mape": mape}
        mlflow.log_metrics(metrics)
        print(f"  MAE:  {mae:.2f}")
        print(f"  RMSE: {rmse:.2f}")
        print(f"  R2:   {r2:.4f}")
        print(f"  MAPE: {mape:.2f}%")

        # Feature importance
        importances = dict(zip(FEATURES, model.feature_importances_))
        for feat, imp in sorted(importances.items(), key=lambda x: -x[1]):
            mlflow.log_metric(f"feat_imp_{feat}", round(imp, 4))

        # Save model
        os.makedirs(MODEL_DIR, exist_ok=True)
        model_path = os.path.join(MODEL_DIR, "flight_model.pkl")
        joblib.dump(model, model_path)
        mlflow.sklearn.log_model(model, "model")
        print(f"Model saved to {model_path}")

        # Log dataset info
        mlflow.log_param("n_train_rows", len(X_train))
        mlflow.log_param("n_test_rows",  len(X_test))
        mlflow.log_param("features",     str(FEATURES))

        print(f"\nRun complete. MLflow run ID: {run.info.run_id}")
        return metrics


if __name__ == "__main__":
    train()
