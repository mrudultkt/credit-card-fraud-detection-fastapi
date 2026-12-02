"""FastAPI scoring service for credit card fraud detection.

Run locally:   uvicorn app.main:app --reload
Docs:          http://localhost:8000/docs
"""
from __future__ import annotations

import time

import numpy as np
from fastapi import FastAPI

from app.model import RAW_FEATURES, FraudModel
from app.schemas import BatchRequest, BatchResponse, PredictionResponse, Transaction

NOTICE = ("Decision support only: a High or Medium risk tier is a recommendation for human review, "
          "not a reason to block a card or decline a payment automatically.")

model = FraudModel()   # loaded once at start-up; no retraining

app = FastAPI(
    title="Credit Card Fraud Scoring API",
    version=model.version,
    description=(
        "Scores card transactions for fraud risk with an XGBoost model trained on the Kaggle "
        "Credit Card Fraud Detection dataset. Returns the fraud probability, a risk tier "
        "(High / Medium / Low), a review recommendation and the features that drove the score. "
        + NOTICE
    ),
)


def to_matrix(transactions: list[Transaction]) -> np.ndarray:
    return np.array([[getattr(t, col) for col in RAW_FEATURES] for t in transactions], dtype=float)


@app.get("/health", tags=["Service"])
def health() -> dict:
    """Liveness check: confirms the service is up and the model is loaded."""
    return {"status": "ok", "model_loaded": True, "model_version": model.version}


@app.get("/model-info", tags=["Service"])
def model_info() -> dict:
    """Model metadata: features, thresholds, evaluation results and intended use."""
    cfg = model.config
    return {
        "model_version": cfg["model_version"],
        "model_type": cfg["model_type"],
        "trained_on": cfg["trained_on"],
        "input_fields": RAW_FEATURES,
        "model_features": cfg["features"],
        "thresholds": cfg["thresholds"],
        "risk_tiers": cfg["risk_tiers"],
        "test_metrics": cfg["test_metrics"],
        "intended_use": cfg["intended_use"],
        "limitations": cfg["limitations"],
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Scoring"])
def predict(transaction: Transaction) -> dict:
    """Score a single transaction."""
    start = time.perf_counter()
    result = model.score(to_matrix([transaction]))[0]
    return {**result, "model_version": model.version,
            "latency_ms": round((time.perf_counter() - start) * 1000, 3), "notice": NOTICE}


@app.post("/predict/batch", response_model=BatchResponse, tags=["Scoring"])
def predict_batch(request: BatchRequest) -> dict:
    """Score up to 1,000 transactions in one request."""
    start = time.perf_counter()
    results = model.score(to_matrix(request.transactions))
    counts = {tier: sum(r["risk_tier"] == tier for r in results) for tier in ("High", "Medium", "Low")}
    return {"predictions": results, "tier_counts": counts, "model_version": model.version,
            "latency_ms": round((time.perf_counter() - start) * 1000, 3), "notice": NOTICE}
