"""Load the saved fraud model and score raw card transactions.

The artifacts in models/ are produced by Phase 5 of Credit_Card_Fraud_Detection.ipynb:
- xgb_model.json      the trained XGBoost model (native XGBoost format, no pickle)
- model_config.json   feature list, scaler statistics, thresholds and metadata

The preprocessing below reproduces engineer_features() and the StandardScaler from the
notebook exactly, so the API returns the same probabilities as the notebook.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import xgboost as xgb

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
RAW_FEATURES = ["Time"] + PCA_FEATURES + ["Amount"]          # input columns, in this order
MODEL_FEATURES = PCA_FEATURES + ["Log_Amount", "Hour_sin", "Hour_cos"]

ACTIONS = {
    "High": "Priority review by a fraud analyst",
    "Medium": "Add to the lower-priority review queue",
    "Low": "No action",
}


class FraudModel:
    """Fraud scoring model: raw transactions in, fraud probability and risk tier out."""

    def __init__(self, models_dir: Path = MODELS_DIR):
        models_dir = Path(models_dir)
        self.config = json.loads((models_dir / "model_config.json").read_text())

        if self.config["features"] != MODEL_FEATURES:
            raise ValueError("Feature list in model_config.json does not match the scoring code")

        self.version = self.config["model_version"]
        self.alert_threshold = float(self.config["thresholds"]["alert"])
        self.review_threshold = float(self.config["thresholds"]["review"])
        self.n_trees = int(self.config["n_trees"])
        self.mean = np.asarray(self.config["scaler"]["mean"], dtype=float)
        self.scale = np.asarray(self.config["scaler"]["scale"], dtype=float)

        self.booster = xgb.Booster()
        self.booster.load_model(str(models_dir / self.config["model_file"]))

    # ------------------------------------------------------------------ preprocessing
    def prepare(self, raw: np.ndarray) -> np.ndarray:
        """Raw columns (Time, V1-V28, Amount) -> scaled model features."""
        raw = np.atleast_2d(np.asarray(raw, dtype=float))
        time, pca, amount = raw[:, 0], raw[:, 1:29], raw[:, 29]
        hour = np.floor(time / 3600) % 24                       # approximate hour of day
        features = np.column_stack([
            pca,
            np.log1p(amount),                                   # Log_Amount
            np.sin(2 * np.pi * hour / 24),                      # Hour_sin
            np.cos(2 * np.pi * hour / 24),                      # Hour_cos
        ])
        return (features - self.mean) / self.scale

    # ------------------------------------------------------------------ scoring
    def risk_tier(self, probability: float) -> str:
        if probability >= self.alert_threshold:
            return "High"
        if probability >= self.review_threshold:
            return "Medium"
        return "Low"

    def predict_proba(self, raw: np.ndarray) -> np.ndarray:
        matrix = xgb.DMatrix(self.prepare(raw), feature_names=MODEL_FEATURES)
        return self.booster.predict(matrix, iteration_range=(0, self.n_trees))

    def score(self, raw: np.ndarray, top_n: int = 5) -> list[dict]:
        """Score one or more transactions and explain each prediction.

        top_factors are exact SHAP contributions (log-odds) from XGBoost: positive values
        push the transaction towards fraud, negative values towards genuine.
        """
        matrix = xgb.DMatrix(self.prepare(raw), feature_names=MODEL_FEATURES)
        probabilities = self.booster.predict(matrix, iteration_range=(0, self.n_trees))
        contributions = self.booster.predict(matrix, pred_contribs=True, iteration_range=(0, self.n_trees))[:, :-1]

        results = []
        for probability, contrib in zip(probabilities, contributions):
            probability = float(probability)
            tier = self.risk_tier(probability)
            top = np.argsort(-np.abs(contrib))[:top_n]
            results.append({
                "fraud_probability": round(probability, 6),
                "risk_tier": tier,
                "review_recommended": tier != "Low",
                "recommended_action": ACTIONS[tier],
                "top_factors": [
                    {
                        "feature": MODEL_FEATURES[i],
                        "contribution": round(float(contrib[i]), 4),
                        "direction": "towards fraud" if contrib[i] > 0 else "towards genuine",
                    }
                    for i in top
                ],
            })
        return results
