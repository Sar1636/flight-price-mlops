# Flight Price Prediction — Azure MLOps Pipeline

**Author:** Kwabena Sarpong  
**Stack:** Azure Machine Learning · Azure Kubernetes Service · Terraform · GitHub Actions · LangSmith · Azure OpenAI

---

## What This Project Demonstrates

| Capability                                     | Implementation                                                           |
| ---------------------------------------------- | ------------------------------------------------------------------------ |
| Model training at scale                        | Azure ML pipeline + MLflow experiment tracking                           |
| Model registry & versioning                    | Azure ML Model Registry with performance tags                            |
| Infrastructure as Code                         | Terraform — all Azure resources provisioned reproducibly                 |
| Continuous Integration / Continuous Deployment | GitHub Actions — train → build → deploy → smoke test                     |
| Container orchestration                        | Azure Kubernetes Service with Horizontal Pod Autoscaler                  |
| Production observability                       | LangSmith traces + Azure Monitor                                         |
| Drift detection                                | Kolmogorov-Smirnov test + Population Stability Index, weekly             |
| Generative AI layer                            | Azure OpenAI Retrieval-Augmented Generation for natural language queries |
| Zero-downtime deployment                       | Rolling updates with automatic rollback on failure                       |

---

## Architecture

```
Kaggle Dataset
      ↓
Azure Synapse / Local ETL
      ↓
Azure ML Pipeline (train.py → azure_train.py)
      ↓
Azure ML Model Registry  ←── MLflow experiment tracking
      ↓
GitHub Actions CI/CD
      ↓
Docker image → Azure Container Registry
      ↓
Azure Kubernetes Service (AKS)
      ↓
FastAPI REST endpoint (/predict  /query  /health  /metrics)
      ↓
LangSmith observability  +  Azure Monitor
```

---

## Project Structure

```
flight-price-mlops/
├── data/
│   └── download_data.py          # Kaggle dataset download
├── train.py                      # Local training with MLflow
├── azure_train.py                # Azure ML training submission
├── drift_detection.py            # Feature + prediction drift monitoring
├── api/
│   ├── app.py                    # FastAPI inference + RAG endpoints
│   ├── Dockerfile
│   └── requirements.txt
├── k8s/
│   └── deployment.yaml           # AKS deployment + Service + HPA
├── infra/
│   └── main.tf                   # Terraform — all Azure resources
├── .github/
│   └── workflows/
│       └── deploy.yml            # Full CI/CD pipeline
└── README.md
```

---

## Quick Start

### 1. Provision Infrastructure

```bash
cd infra
terraform init
terraform plan
terraform apply
```

### 2. Download Data

```bash
export KAGGLE_USERNAME=your_username
export KAGGLE_KEY=your_key
python data/download_data.py
```

### 3. Train Locally

```bash
pip install scikit-learn mlflow joblib numpy pandas
python train.py
# MLflow UI: mlflow ui  →  http://localhost:5000
```

### 4. Train on Azure ML

```bash
export AZURE_SUBSCRIPTION_ID=your_sub_id
python azure_train.py
```

### 5. Run API Locally

```bash
cd api
pip install -r requirements.txt
cp ../model/flight_model.pkl .
uvicorn app:app --reload
# API docs: http://localhost:8000/docs
```

### 6. Deploy to AKS

```bash
# Set GitHub secrets (see below), then push to main
git push origin main
# GitHub Actions handles the rest automatically
```

---

## GitHub Secrets Required

| Secret                  | Description                                            |
| ----------------------- | ------------------------------------------------------ |
| `AZURE_CREDENTIALS`     | Service principal JSON from `az ad sp create-for-rbac` |
| `AZURE_SUBSCRIPTION_ID` | Azure subscription ID                                  |
| `LANGSMITH_API_KEY`     | LangSmith API key from smith.langchain.com             |
| `AZURE_OPENAI_ENDPOINT` | Azure OpenAI endpoint URL                              |
| `AZURE_OPENAI_KEY`      | Azure OpenAI API key                                   |

---

## API Endpoints

### POST /predict

```json
Request:
{
  "airline": "Vistara",
  "source_city": "Delhi",
  "destination_city": "Mumbai",
  "departure_time": "Morning",
  "arrival_time": "Afternoon",
  "stops": "zero",
  "travel_class": "Economy",
  "duration": 2.5,
  "days_left": 15
}

Response:
{
  "prediction_id": "uuid",
  "predicted_price_inr": 8432.50,
  "price_band_low": 7589.25,
  "price_band_high": 9275.75,
  "price_category": "mid-range",
  "model_version": "1.0.0",
  "latency_ms": 12.4
}
```

### POST /query (Azure OpenAI RAG)

```json
Request:
{"question": "Which airline is cheapest for Delhi to Mumbai?"}

Response:
{"answer": "Based on current predictions, budget carriers...", "run_id": "uuid"}
```

### GET /health

```json
{ "status": "healthy", "model_loaded": true, "model_version": "1.0.0" }
```

### GET /metrics

```json
{
  "total_requests": 1024,
  "avg_latency_ms": 14.2,
  "avg_predicted_price": 9821.4
}
```

---

## CI/CD Pipeline

| Trigger                             | Action                              |
| ----------------------------------- | ----------------------------------- |
| Push to `main`                      | Lint → Build → Deploy → Smoke test  |
| Weekly cron (Monday 2am)            | Retrain → Register → Build → Deploy |
| Commit message contains `[retrain]` | Force retraining                    |
| Deployment failure                  | Automatic rollback                  |

---

## Drift Detection

Run weekly:

```bash
python drift_detection.py
```

Checks Kolmogorov-Smirnov statistic and Population Stability Index on `duration` and `days_left` features.
Writes `drift_report.json` and triggers retraining alert if drift exceeds thresholds.

---
