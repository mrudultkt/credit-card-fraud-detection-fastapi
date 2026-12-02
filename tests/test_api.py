"""Automated tests for the fraud scoring API.

Run from the project root:  pytest -q
"""
import json
import warnings
from pathlib import Path

import pytest

warnings.filterwarnings("ignore", message=".*httpx.*")
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.model import RAW_FEATURES  # noqa: E402

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "app" / "sample_payloads"
MANIFEST = json.loads((SAMPLES_DIR / "manifest.json").read_text())

client = TestClient(app)


def load(file_name):
    return json.loads((SAMPLES_DIR / file_name).read_text())


# ---------------------------------------------------------------- service endpoints
def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True


def test_model_info():
    body = client.get("/model-info").json()
    assert body["input_fields"] == RAW_FEATURES
    assert body["thresholds"] == {"alert": 0.5, "review": 0.01}
    assert "human review" in body["intended_use"]


# ---------------------------------------------------------------- predictions
@pytest.mark.parametrize("sample", MANIFEST, ids=[m["file"] for m in MANIFEST])
def test_sample_payloads_match_notebook(sample):
    """Every sample gets the probability and risk tier recorded in the notebook."""
    response = client.post("/predict", json=load(sample["file"]))
    assert response.status_code == 200
    body = response.json()
    assert body["risk_tier"] == sample["expected_risk_tier"]
    assert body["fraud_probability"] == pytest.approx(sample["expected_probability"], abs=1e-5)
    assert body["review_recommended"] == (body["risk_tier"] != "Low")
    assert len(body["top_factors"]) == 5


def test_response_contains_decision_support_notice():
    body = client.post("/predict", json=load(MANIFEST[0]["file"])).json()
    assert "human review" in body["notice"]


def test_batch_matches_single_predictions():
    batch = load("batch_example.json")
    response = client.post("/predict/batch", json=batch)
    assert response.status_code == 200
    body = response.json()
    assert len(body["predictions"]) == len(batch["transactions"])
    for prediction, sample in zip(body["predictions"], MANIFEST):
        assert prediction["risk_tier"] == sample["expected_risk_tier"]
    assert sum(body["tier_counts"].values()) == len(batch["transactions"])


# ---------------------------------------------------------------- input validation
VALID = load(MANIFEST[0]["file"])


@pytest.mark.parametrize("payload, field", [
    ({k: v for k, v in VALID.items() if k != "V5"}, "V5"),         # missing field
    ({**VALID, "Amount": -1.0}, "Amount"),                          # negative amount
    ({**VALID, "Time": -5.0}, "Time"),                              # negative time
    ({**VALID, "V1": "abc"}, "V1"),                                 # not a number
    ({**VALID, "CardNumber": 1234}, "CardNumber"),                  # unexpected field
])
def test_invalid_transactions_are_rejected(payload, field):
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][-1] == field


def test_empty_batch_is_rejected():
    assert client.post("/predict/batch", json={"transactions": []}).status_code == 422


def test_oversized_batch_is_rejected():
    assert client.post("/predict/batch", json={"transactions": [VALID] * 1001}).status_code == 422
