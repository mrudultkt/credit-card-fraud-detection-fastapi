"""Request and response schemas for the fraud scoring API."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# Example shown in the interactive API docs: a real transaction from the test set
_EXAMPLE_FILE = Path(__file__).resolve().parent / "sample_payloads" / "02_fraud_high_risk.json"
EXAMPLE_TRANSACTION = json.loads(_EXAMPLE_FILE.read_text()) if _EXAMPLE_FILE.exists() else {}


class Transaction(BaseModel):
    """One card transaction in the format of the Kaggle dataset (without the Class label)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False,
                              json_schema_extra={"example": EXAMPLE_TRANSACTION})

    Time: float = Field(..., ge=0, description="Seconds elapsed since the first transaction of the recording; only the hour of day is used")
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float = Field(..., ge=0, description="Transaction amount (EUR)")


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transactions: list[Transaction] = Field(..., min_length=1, max_length=1000)


class Factor(BaseModel):
    feature: str
    contribution: float = Field(..., description="SHAP contribution in log-odds")
    direction: Literal["towards fraud", "towards genuine"]


class Prediction(BaseModel):
    fraud_probability: float
    risk_tier: Literal["High", "Medium", "Low"]
    review_recommended: bool
    recommended_action: str
    top_factors: list[Factor]


class PredictionResponse(Prediction):
    model_version: str
    latency_ms: float
    notice: str


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    tier_counts: dict[str, int]
    model_version: str
    latency_ms: float
    notice: str
