"""
Flight Price Prediction REST API
- POST /predict  : predict flight price
- POST /query    : natural language query via Azure OpenAI RAG
- GET  /health   : health check
- GET  /metrics  : basic prediction statistics
"""

import os
import time
import uuid
import joblib
import numpy as np
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from langsmith import Client as LangSmithClient
from langsmith.run_helpers import traceable
from openai import AzureOpenAI
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── APP SETUP ────────────────────────────────────────────────
app = FastAPI(
    title="Flight Price Prediction API",
    description="Azure ML deployed flight price prediction model with LangSmith observability",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── LOAD MODEL ───────────────────────────────────────────────
MODEL_PATH = os.environ.get("MODEL_PATH", "model/flight_model.pkl")
MODEL_VERSION = os.environ.get("MODEL_VERSION", "1.0.0")

try:
    model = joblib.load(MODEL_PATH)
    logger.info(f"Model loaded from {MODEL_PATH}")
except Exception as e:
    logger.error(f"Failed to load model: {e}")
    model = None

# ── CLIENTS ──────────────────────────────────────────────────
ls_client = LangSmithClient(
    api_key=os.environ.get("LANGSMITH_API_KEY", "")
) if os.environ.get("LANGSMITH_API_KEY") else None

openai_client = AzureOpenAI(
    azure_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT", ""),
    api_key=os.environ.get("AZURE_OPENAI_KEY", ""),
    api_version="2024-02-01",
) if os.environ.get("AZURE_OPENAI_ENDPOINT") else None

# ── IN-MEMORY METRICS ────────────────────────────────────────
prediction_stats = {
    "total_requests": 0,
    "total_latency_ms": 0.0,
    "predictions": [],
}

# ── SCHEMAS ──────────────────────────────────────────────────
AIRLINE_MAP = {
    "SpiceJet": 0, "AirAsia": 1, "Vistara": 2,
    "GO_FIRST": 3, "Indigo": 4, "Air_India": 5
}
CITY_MAP = {
    "Delhi": 0, "Mumbai": 1, "Bangalore": 2,
    "Kolkata": 3, "Hyderabad": 4, "Chennai": 5
}
TIME_MAP = {
    "Early_Morning": 0, "Morning": 1, "Afternoon": 2,
    "Evening": 3, "Night": 4, "Late_Night": 5
}
STOPS_MAP = {"zero": 0, "one": 1, "two_or_more": 2}
CLASS_MAP  = {"Economy": 0, "Business": 1}


class FlightRequest(BaseModel):
    airline:          str = Field(..., example="Vistara")
    source_city:      str = Field(..., example="Delhi")
    destination_city: str = Field(..., example="Mumbai")
    departure_time:   str = Field(..., example="Morning")
    arrival_time:     str = Field(..., example="Afternoon")
    stops:            str = Field(..., example="zero")
    travel_class:     str = Field(..., example="Economy")
    duration:         float = Field(..., example=2.5, description="Flight duration in hours")
    days_left:        int   = Field(..., example=15,  description="Days until departure")


class FlightResponse(BaseModel):
    prediction_id:        str
    predicted_price_inr:  float
    price_band_low:       float
    price_band_high:      float
    price_category:       str
    model_version:        str
    latency_ms:           float


class QueryRequest(BaseModel):
    question: str = Field(..., example="Which airline is cheapest for Delhi to Mumbai?")


class QueryResponse(BaseModel):
    question: str
    answer:   str
    run_id:   str


class HealthResponse(BaseModel):
    status:        str
    model_loaded:  bool
    model_version: str


# ── HELPERS ──────────────────────────────────────────────────
def encode_request(req: FlightRequest) -> np.ndarray:
    return np.array([[
        AIRLINE_MAP.get(req.airline, 0),
        CITY_MAP.get(req.source_city, 0),
        CITY_MAP.get(req.destination_city, 0),
        TIME_MAP.get(req.departure_time, 0),
        TIME_MAP.get(req.arrival_time, 0),
        STOPS_MAP.get(req.stops, 0),
        CLASS_MAP.get(req.travel_class, 0),
        req.duration,
        req.days_left,
    ]])


def price_category(price: float) -> str:
    if price < 5000:   return "budget"
    if price < 15000:  return "mid-range"
    if price < 30000:  return "premium"
    return "luxury"


def log_to_langsmith(run_id: str, name: str, inputs: dict, outputs: dict, metadata: dict):
    if not ls_client:
        return
    try:
        ls_client.create_run(
            id=run_id,
            name=name,
            run_type="chain",
            inputs=inputs,
            outputs=outputs,
            extra=metadata,
        )
        ls_client.update_run(run_id, end_time=None)
    except Exception as e:
        logger.warning(f"LangSmith logging failed: {e}")


# ── ENDPOINTS ────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="healthy",
        model_loaded=model is not None,
        model_version=MODEL_VERSION,
    )


@app.get("/metrics")
def metrics():
    total = prediction_stats["total_requests"]
    avg_latency = (
        prediction_stats["total_latency_ms"] / total
        if total > 0 else 0
    )
    recent = prediction_stats["predictions"][-10:]
    avg_price = np.mean(recent) if recent else 0
    return {
        "total_requests":    total,
        "avg_latency_ms":    round(avg_latency, 2),
        "avg_predicted_price": round(float(avg_price), 2),
        "model_version":     MODEL_VERSION,
    }


@app.post("/predict", response_model=FlightResponse)
def predict(req: FlightRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start      = time.time()
    run_id     = str(uuid.uuid4())
    features   = encode_request(req)
    price      = float(model.predict(features)[0])
    latency_ms = (time.time() - start) * 1000

    # Update stats
    prediction_stats["total_requests"]  += 1
    prediction_stats["total_latency_ms"] += latency_ms
    prediction_stats["predictions"].append(price)
    if len(prediction_stats["predictions"]) > 1000:
        prediction_stats["predictions"] = prediction_stats["predictions"][-1000:]

    response = FlightResponse(
        prediction_id=run_id,
        predicted_price_inr=round(price, 2),
        price_band_low=round(price * 0.9, 2),
        price_band_high=round(price * 1.1, 2),
        price_category=price_category(price),
        model_version=MODEL_VERSION,
        latency_ms=round(latency_ms, 2),
    )

    # Log to LangSmith
    log_to_langsmith(
        run_id=run_id,
        name="flight-price-prediction",
        inputs=req.dict(),
        outputs={"predicted_price_inr": price, "price_category": price_category(price)},
        metadata={"latency_ms": latency_ms, "model_version": MODEL_VERSION},
    )

    return response


SYSTEM_PROMPT = """You are a flight pricing analyst assistant for an airline booking platform.
Answer questions about flight prices, routes and travel patterns using only the context provided.
Be concise. If the context does not contain enough information, say so clearly.
Never invent prices, routes or statistics not present in the context."""


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if openai_client is None:
        raise HTTPException(status_code=503, detail="Azure OpenAI not configured")

    run_id = str(uuid.uuid4())

    # Build context from recent prediction stats
    recent = prediction_stats["predictions"][-100:]
    avg_price = round(float(np.mean(recent)), 2) if recent else "N/A"
    context = f"""
Recent prediction statistics:
- Total predictions served: {prediction_stats['total_requests']}
- Average predicted price (last 100): INR {avg_price}
- Model version: {MODEL_VERSION}

Supported routes: Delhi, Mumbai, Bangalore, Kolkata, Hyderabad, Chennai
Supported airlines: SpiceJet, AirAsia, Vistara, GO_FIRST, Indigo, Air India
Travel classes: Economy, Business
Stops: zero (non-stop), one, two_or_more
"""

    response = openai_client.chat.completions.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": f"Context:\n{context}\n\nQuestion: {req.question}"},
        ],
        temperature=0.1,
        max_tokens=300,
    )
    answer = response.choices[0].message.content

    log_to_langsmith(
        run_id=run_id,
        name="flight-rag-query",
        inputs={"question": req.question, "context": context},
        outputs={"answer": answer},
        metadata={"model": "gpt-4", "run_id": run_id},
    )

    return QueryResponse(question=req.question, answer=answer, run_id=run_id)
