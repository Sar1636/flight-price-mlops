"""
Submit training job to Azure ML and register the model.
Run: python azure_train.py

Requires environment variables:
  AZURE_SUBSCRIPTION_ID
  AZURE_RESOURCE_GROUP   (default: flight-mlops-rg)
  AZURE_ML_WORKSPACE     (default: flight-mlops-ws)
"""

import os
import sys
from azure.ai.ml import MLClient, command, Input
from azure.ai.ml.entities import (
    AmlCompute, Data, Environment, Model, ManagedOnlineEndpoint,
    ManagedOnlineDeployment, CodeConfiguration
)
from azure.ai.ml.constants import AssetTypes
from azure.identity import DefaultAzureCredential


# ── CONFIG ───────────────────────────────────────────────────
SUBSCRIPTION_ID = os.environ["AZURE_SUBSCRIPTION_ID"]
RESOURCE_GROUP  = os.environ.get("AZURE_RESOURCE_GROUP", "flight-mlops-rg")
WORKSPACE       = os.environ.get("AZURE_ML_WORKSPACE",   "flight-mlops-ws")
COMPUTE_NAME    = "cpu-cluster"
EXPERIMENT_NAME = "flight-price-prediction"
MODEL_NAME      = "flight-price-model"


def get_client() -> MLClient:
    return MLClient(
        DefaultAzureCredential(),
        subscription_id=SUBSCRIPTION_ID,
        resource_group_name=RESOURCE_GROUP,
        workspace_name=WORKSPACE,
    )


def ensure_compute(ml_client: MLClient):
    """Create compute cluster if it does not exist."""
    try:
        ml_client.compute.get(COMPUTE_NAME)
        print(f"Compute '{COMPUTE_NAME}' already exists.")
    except Exception:
        print(f"Creating compute cluster '{COMPUTE_NAME}'...")
        cluster = AmlCompute(
            name=COMPUTE_NAME,
            type="amlcompute",
            size="STANDARD_D2_V2",
            min_instances=0,
            max_instances=4,
            idle_time_before_scale_down=120,
        )
        ml_client.compute.begin_create_or_update(cluster).result()
        print("Compute cluster created.")


def register_dataset(ml_client: MLClient) -> str:
    """Register the flight dataset as an Azure ML data asset."""
    data_asset = Data(
        path="data/Clean_Dataset.csv",
        type=AssetTypes.URI_FILE,
        name="flight-price-dataset",
        description="Ease My Trip flight price dataset",
        version="1",
    )
    try:
        ml_client.data.create_or_update(data_asset)
        print("Dataset registered.")
    except Exception as e:
        print(f"Dataset may already exist: {e}")
    return f"azureml:flight-price-dataset:1"


def submit_training(ml_client: MLClient) -> str:
    """Submit training job to Azure ML."""
    job = command(
        code=".",
        command="python train.py",
        environment="AzureML-sklearn-1.0-ubuntu20.04-py38-cpu:1",
        compute=COMPUTE_NAME,
        experiment_name=EXPERIMENT_NAME,
        display_name="flight-price-train",
        description="Train gradient boosting model for flight price prediction",
        environment_variables={
            "DATA_PATH": "data/Clean_Dataset.csv",
            "MLFLOW_TRACKING_URI": "azureml://",
        },
    )
    returned_job = ml_client.jobs.create_or_update(job)
    print(f"Job submitted: {returned_job.name}")
    print(f"Job URL: {returned_job.studio_url}")

    # Stream logs
    ml_client.jobs.stream(returned_job.name)
    print(f"Job completed: {returned_job.name}")
    return returned_job.name


def register_model(ml_client: MLClient, job_name: str) -> str:
    """Register trained model in Azure ML model registry."""
    model = Model(
        path=f"azureml://jobs/{job_name}/outputs/artifacts/paths/model/",
        name=MODEL_NAME,
        type=AssetTypes.CUSTOM_MODEL,
        description="Gradient Boosting Regressor for flight price prediction",
        tags={
            "framework": "scikit-learn",
            "task":      "regression",
            "dataset":   "ease-my-trip",
        },
    )
    registered = ml_client.models.create_or_update(model)
    print(f"Model registered: {registered.name} v{registered.version}")
    return registered.version


def main():
    print("=== Azure ML Training Pipeline ===")
    ml_client = get_client()

    print("\n1. Ensuring compute cluster exists...")
    ensure_compute(ml_client)

    print("\n2. Registering dataset...")
    register_dataset(ml_client)

    print("\n3. Submitting training job...")
    job_name = submit_training(ml_client)

    print("\n4. Registering model...")
    version = register_model(ml_client, job_name)

    print(f"\n=== Pipeline complete. Model: {MODEL_NAME} v{version} ===")


if __name__ == "__main__":
    main()
