# Credit Card Fraud Detection with Model Deployment

AI/ML Specialisation Capstone Project (Project 9, FinTech / Risk Analytics).

An end-to-end fraud detection pipeline: it predicts the **probability that a card transaction is fraudulent**, evaluates models with metrics suited to highly imbalanced data, and serves predictions through a **FastAPI scoring API**.

> **Status:** in progress. Environment setup, data access and **Phases 1-4** of the notebook (data validation, EDA, preprocessing, baseline models, MLP neural network with tuning, XGBoost comparison, threshold selection and final test-set evaluation) are complete. The scoring API (Phase 5) is still being built.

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
├── Credit_Card_Fraud_Detection.ipynb   # main notebook: EDA, preprocessing, modelling, evaluation
├── data/
│   └── creditcard.csv                  # dataset (not committed; see "Get the data")
├── scripts/
│   └── download_data.py                # reproducible download and validation of the dataset
├── models/                             # (planned) trained model, scaler and decision threshold
├── reports/                            # (planned) figures and evaluation report
├── app/                                # (planned) FastAPI scoring API and sample JSON payloads
├── requirements.txt                    # pinned Python dependencies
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

## 8. Scoring API *(planned)*

A FastAPI service will load the saved model without retraining, accept a transaction as JSON, and return the fraud probability, a risk level and a "review recommended" flag. Run instructions, sample payloads (at least three sample predictions and one known failure case) and example responses will be added here.

## 9. Results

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
- Latency is about 1.8 ms per transaction (median, full preprocessing and model, on a laptop CPU).
- **Verdict:** the model is usable as a **decision-support tool for fraud analysts**, with human review before any action.

## 10. Limitations and Responsible Use

- **About 1 in 4 frauds is missed** at the High tier. Ten test frauds look completely genuine in this feature space; catching them would need cardholder history, merchant and device data that this dataset does not contain.
- **Few frauds for evaluation:** with only 71 test frauds, all metrics have wide confidence intervals. Recall was 10 points lower on the test set than on the validation set.
- **Old, narrow data:** two days of European card transactions from 2013. Fraud patterns drift, so the model would need monitoring and regular retraining.
- **Random rather than time-based split:** performance on future transactions may be lower than measured.
- **Assumed costs:** the threshold analysis uses illustrative costs (€25 per missed fraud plus the amount, €10 per false alarm).
- **No interpretability or fairness audit is possible:** the features are anonymised PCA components, and there are no customer attributes to check for bias.
- **Responsible use:** the model only flags transactions for **human review**. It must not block cards or decline payments automatically.
