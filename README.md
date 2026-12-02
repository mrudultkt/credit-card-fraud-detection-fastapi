# Credit Card Fraud Detection with Model Deployment

AI/ML Specialisation Capstone Project (Project 9, FinTech / Risk Analytics).

An end-to-end fraud detection pipeline: it predicts the **probability that a card transaction is fraudulent**, evaluates models with metrics suited to highly imbalanced data, and serves predictions through a **FastAPI scoring API**.

> **Status:** in progress. Environment setup, data access and **Phases 1-3** of the notebook (data validation, EDA, preprocessing, baseline models, MLP neural network with tuning, and XGBoost comparison) are complete. Sections marked *(planned)* are still being built.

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

## 7. Approach *(planned)*

1. **Data validation:** schema and label checks, duplicate removal.
2. **EDA:** class imbalance, transaction amount and time patterns, feature separation between fraud and genuine transactions.
3. **Preprocessing:** stratified train / validation / test split (70 / 15 / 15); the scaler is fitted on training data only.
4. **Baseline models:** Logistic Regression and Random Forest.
5. **Imbalance handling:** class weights, SMOTE (applied to training data only) and decision-threshold tuning on the validation set.
6. **Advanced model:** MLP neural network (TensorFlow/Keras) with hyperparameter tuning and experiment tracking; optional XGBoost comparison.
7. **Evaluation:** a single final evaluation on the holdout test set covering precision, recall, F1, PR-AUC, ROC-AUC, the confusion matrix, false-positive cost, error analysis and inference latency.

## 8. Scoring API *(planned)*

A FastAPI service will load the saved model without retraining, accept a transaction as JSON, and return the fraud probability, a risk level and a "review recommended" flag. Run instructions, sample payloads (at least three sample predictions and one known failure case) and example responses will be added here.

## 9. Results *(planned)*

The model comparison table and the final test-set results will be added here.

## 10. Limitations and Responsible Use *(planned)*

This section will be completed after evaluation. Known limitations so far:

- The features are anonymised PCA components, which limits business interpretability.
- The data covers only two days of European card transactions from 2013 and may not reflect current fraud patterns.
- With only 492 fraud cases, the test set contains roughly 70 frauds, so the metrics carry noticeable uncertainty.
