# Credit Card Fraud Detection with Model Deployment

AI/ML Specialisation Capstone Project (Project 9, FinTech / Risk Analytics).

An end-to-end fraud detection pipeline: it predicts the **probability that a card transaction is fraudulent**, evaluates models with metrics suited to highly imbalanced data, and serves predictions through a **FastAPI scoring API** with a **Streamlit dashboard** for fraud analysts. Both run in **Docker**.

**Quick start** (after cloning, with Docker installed):

```bash
docker compose up --build
# API docs:  http://localhost:8000/docs
# Dashboard: http://localhost:8501
```

---

## 1. Problem Statement

Financial institutions need to detect fraudulent card transactions quickly while keeping false positives low for legitimate customers. Fraud is extremely rare (about 0.17% of transactions), so a model that never predicts fraud would still be 99.8% accurate. **Accuracy is therefore not used to judge the models.** They are judged on precision, recall, F1-score, PR-AUC and ROC-AUC, the cost of false positives versus missed fraud, and inference latency.

**Intended use:** the model is a decision-support tool for fraud analysts. It flags suspicious transactions for **human review**. It must not trigger automated adverse decisions (such as blocking a card) on its own.

## 2. Dataset

| Item | Details |
|---|---|
| Name | Credit Card Fraud Detection (ULB Machine Learning Group) |
| Source | Kaggle: [mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |
| Size | 284,807 transactions, 31 columns (150 MB) |
| Fraud cases | 492 (0.1727%) |
| Features | `Time` (seconds since the first transaction, about 2 days), `Amount`, and `V1` to `V28` (anonymised PCA components) |
| Target | `Class` (1 = fraud, 0 = genuine) |
| Data quality | No missing values; 1,081 duplicate rows (removed before splitting) |

`V1` to `V28` are PCA components released in anonymised form for confidentiality, so they cannot be interpreted in business terms. This limitation is discussed in the evaluation.

## 3. Project Structure

```
root/
├── Credit_Card_Fraud_Detection.ipynb   # main notebook: EDA, modelling, evaluation, deployment artifacts
├── data/
│   └── creditcard.csv                  # dataset (not committed; see "Get the Data")
├── scripts/
│   └── download_data.py                # reproducible download and validation of the dataset
├── models/
│   ├── xgb_model.json                  # trained XGBoost model (native JSON format)
│   └── model_config.json               # features, scaler statistics, thresholds, metrics, intended use
├── reports/
│   ├── experiment_log.csv              # all 30 training experiments with configurations and metrics
│   ├── test_metrics_xgboost.csv        # final test-set metrics with 95% confidence intervals
│   └── test_metrics_all_models.csv     # test-set metrics of the three advanced models
├── app/                                # FastAPI scoring service
│   ├── main.py                         # endpoints: /health, /model-info, /predict, /predict/batch
│   ├── model.py                        # loads the artifacts; preprocessing, scoring, explanations
│   ├── schemas.py                      # request/response validation (Pydantic)
│   ├── requirements.txt                # API-only dependencies (used by Docker)
│   └── sample_payloads/                # sample transactions with known outcomes (incl. failure cases)
├── dashboard/
│   ├── streamlit_app.py                # analyst dashboard (calls the API)
│   └── requirements.txt                # dashboard-only dependencies (used by Docker)
├── docker/
│   ├── api.Dockerfile
│   └── dashboard.Dockerfile
├── docker-compose.yml                  # runs the API and the dashboard together
├── tests/
│   └── test_api.py                     # automated API tests (pytest)
├── requirements.txt                    # full pinned development environment
└── README.md
```

## 4. Setup

**Requirements:** macOS or Linux, Python **3.12**. TensorFlow does not support Python 3.15 yet.

```bash
# 1. (macOS only) Install Python 3.12 and the OpenMP runtime needed by XGBoost
brew install python@3.12 libomp

# 2. Create and activate a virtual environment
python3.12 -m venv .venv
source .venv/bin/activate

# 3. Install the dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Register the environment as a Jupyter kernel
python -m ipykernel install --user --name fraud-capstone --display-name "Python 3.12 (fraud-capstone)"
```

## 5. Get the Data

```bash
python scripts/download_data.py
```

The script saves the dataset to `data/creditcard.csv` and validates it (SHA-256 hash, 284,807 rows, 492 fraud cases).

- If Kaggle API credentials are configured (`~/.kaggle/kaggle.json`, with `pip install kaggle`), it downloads from Kaggle.
- Otherwise it downloads the identical public copy of the dataset hosted by TensorFlow (`storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`).

Never commit `kaggle.json`. It is listed in `.gitignore`.

## 6. Run the Notebook

Open `Credit_Card_Fraud_Detection.ipynb` in Jupyter, VS Code or PyCharm, select the **Python 3.12 (fraud-capstone)** kernel (or the `.venv` interpreter), and run all cells.

## 7. Approach

1. **Data validation:** schema and label checks, duplicate removal.
2. **EDA:** class imbalance, transaction amount and time patterns, feature separation between fraud and genuine transactions.
3. **Preprocessing:** stratified train / validation / test split (70 / 15 / 15); the scaler is fitted on training data only.
4. **Baseline models:** Logistic Regression and Random Forest.
5. **Imbalance handling:** class weights, SMOTE (applied to training data only) and decision-threshold tuning on the validation set.
6. **Advanced models:** MLP neural network (TensorFlow/Keras) with hyperparameter tuning, a seed-robustness check and experiment tracking (`reports/experiment_log.csv`); XGBoost comparison. **XGBoost** was chosen for deployment before the test set was used.
7. **Threshold selection** on the validation set using the score distribution and a cost-sensitivity analysis: alert threshold 0.5 (High risk) and review threshold 0.01 (Medium risk).
8. **Evaluation:** a single final evaluation on the holdout test set covering precision, recall, F1, PR-AUC, ROC-AUC (all with bootstrap confidence intervals), the confusion matrix, false-positive cost, segment-wise performance, error analysis with feature contributions, and inference latency.

## 8. Scoring API (FastAPI)

The API loads the saved model from `models/` at start-up. It never retrains. All preprocessing (hour-of-day features, log amount, scaling) happens inside the API, so clients send transactions in the original dataset format.

**Run locally:**

```bash
source .venv/bin/activate
uvicorn app.main:app --port 8000
```

Interactive documentation: **http://localhost:8000/docs**

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Liveness check: service up, model loaded |
| `/model-info` | GET | Model version, features, thresholds, test metrics, intended use and limitations |
| `/predict` | POST | Score one transaction |
| `/predict/batch` | POST | Score up to 1,000 transactions: `{"transactions": [ ... ]}` |

**Input:** one JSON object with `Time` (seconds; only the hour of day is used), `V1` to `V28`, and `Amount` (≥ 0). Invalid input (a missing field, a negative amount, text instead of a number, or an unknown field) is rejected with HTTP **422**.

**Example request and response:**

```bash
curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d @app/sample_payloads/02_fraud_high_risk.json
```

```json
{
  "fraud_probability": 0.9954,
  "risk_tier": "High",
  "review_recommended": true,
  "recommended_action": "Priority review by a fraud analyst",
  "top_factors": [
    {"feature": "V14", "contribution": 5.2729, "direction": "towards fraud"},
    {"feature": "V10", "contribution": 1.7415, "direction": "towards fraud"},
    {"feature": "V12", "contribution": 1.3436, "direction": "towards fraud"},
    ...
  ],
  "model_version": "1.0.0",
  "latency_ms": 0.6,
  "notice": "Decision support only: a High or Medium risk tier is a recommendation for human review, not a reason to block a card or decline a payment automatically."
}
```

`top_factors` are exact SHAP contributions from XGBoost (in log-odds): they show which features pushed the score towards fraud or towards genuine.

**Risk tiers:**

| Tier | Fraud probability | Action |
|---|---|---|
| High | ≥ 0.5 | Priority review by an analyst |
| Medium | 0.01 to 0.5 | Lower-priority review queue |
| Low | < 0.01 | No action |

**Sample predictions** (`app/sample_payloads/`, real test-set transactions):

| File | Actual | Probability | Risk tier | Outcome |
|---|---|---:|---|---|
| `01_genuine_low_risk.json` | Genuine (€15.21) | 0.00001 | Low | Correct |
| `02_fraud_high_risk.json` | Fraud (€112.33) | 0.9954 | High | Correct |
| `03_fraud_medium_risk.json` | Fraud (€18.00) | 0.3757 | Medium | Correct (caught by the review queue) |
| `04_failure_missed_fraud.json` | Fraud (€1,096.99) | 0.0003 | Low | **Known failure: missed fraud** |
| `05_failure_false_alarm.json` | Genuine (€109.90) | 0.9779 | High | **Known failure: false alarm** |

The missed fraud looks completely genuine to the model: its strongest features (V12 and V14) push the score *towards* genuine. `batch_example.json` contains all five transactions for `/predict/batch`, and `manifest.json` records their known outcomes.

**Latency:** about 1.6 ms median and 2.3 ms 99th percentile per `/predict` request over real HTTP on a laptop (Apple Silicon CPU).

## 9. Analyst Dashboard (Streamlit)

The dashboard is an interface for fraud analysts. It calls the scoring API, so start the API first.

```bash
source .venv/bin/activate
uvicorn app.main:app --port 8000          # terminal 1
streamlit run dashboard/streamlit_app.py  # terminal 2  ->  http://localhost:8501
```

- **Score a transaction:** pick a sample (including the failure cases) or edit the JSON, then see the probability, the risk tier, the recommended action and a chart of the features behind the score.
- **Batch scoring:** upload a CSV (`Time`, `V1` to `V28`, `Amount`, and optionally `Class`), see the tier counts and the highest-risk transactions, compare with the true labels if `Class` is present, and download the results.
- **About the model:** thresholds, test-set performance, intended use and limitations.

Set `API_URL` to use an API at a different address (default `http://localhost:8000`).

## 10. Docker

Both services are containerised. The API image contains only the API code, the model artifacts and their dependencies: no TensorFlow, no scikit-learn and no data.

```bash
docker compose up --build        # build and start both services
docker compose down              # stop them
```

| Service | Image | Address |
|---|---|---|
| `api` | `fraud-scoring-api:1.0.0` (python:3.12-slim) | http://localhost:8000/docs |
| `dashboard` | `fraud-dashboard:1.0.0` (python:3.12-slim) | http://localhost:8501 |

Both containers run as a non-root user and have health checks. The dashboard starts only once the API reports healthy, and reaches it at `http://api:8000` on the Compose network.

To run only the API container:

```bash
docker build -f docker/api.Dockerfile -t fraud-scoring-api:1.0.0 .
docker run -p 8000:8000 fraud-scoring-api:1.0.0
```

## 11. Tests

```bash
source .venv/bin/activate
pytest -q
```

16 automated tests check the health and model-info endpoints, check that every sample payload returns the probability and risk tier recorded in the notebook, check batch scoring, and check that invalid input is rejected.

## 12. Results

**Model comparison (validation set, 71 frauds):**

| Model | PR-AUC | Notes |
|---|---:|---|
| Logistic Regression | 0.765 | Linear baseline |
| Random Forest + class weights | 0.859 | Best baseline |
| MLP neural network (64, 32) | 0.858 | Statistically tied with Random Forest |
| **XGBoost** | **0.864** | Chosen for deployment |

**Final test-set results for XGBoost (42,559 transactions, 71 frauds, threshold 0.5):**

| Metric | Value | 95% CI |
|---|---:|---|
| PR-AUC | 0.828 | 0.744 to 0.906 |
| ROC-AUC | 0.975 | 0.945 to 0.996 |
| Precision | 96.3% | 90.6% to 100% |
| Recall | 73.2% | 62.7% to 83.3% |
| F1 | 0.832 | 0.759 to 0.899 |

- The model caught 52 of the 71 frauds and raised 2 false alarms among 42,488 genuine transactions. The High and Medium risk tiers together cover 86% of frauds.
- About 78% of the fraud value was caught. Under the assumed costs, the total cost of errors fell by 77%.
- Latency is about 2.1 ms per transaction for the notebook pipeline (median), and about 1.6 ms per request through the HTTP API, whose NumPy-only preprocessing is lighter than the pandas pipeline in the notebook.
- **Verdict:** the model is usable as a **decision-support tool for fraud analysts**, with human review before any action.

## 13. Limitations and Responsible Use

- **About 1 in 4 frauds is missed** at the High tier. Ten test frauds look completely genuine in this feature space; catching them would need cardholder history, merchant and device data that this dataset does not contain.
- **Few frauds for evaluation:** with only 71 test frauds, all metrics have wide confidence intervals. Recall was 10 points lower on the test set than on the validation set.
- **Old, narrow data:** two days of European card transactions from 2013. Fraud patterns drift, so the model would need monitoring and regular retraining.
- **Random rather than time-based split:** performance on future transactions may be lower than measured.
- **Assumed costs:** the threshold analysis uses illustrative costs (€25 per missed fraud plus the amount, €10 per false alarm).
- **No interpretability or fairness audit is possible:** the features are anonymised PCA components, and there are no customer attributes to check for bias.
- **Responsible use:** the model only flags transactions for **human review**. It must not block cards or decline payments automatically.
