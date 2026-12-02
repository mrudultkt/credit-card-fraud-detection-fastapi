"""Streamlit dashboard for fraud analysts. It calls the FastAPI scoring service.

Run locally (with the API running on port 8000):
    streamlit run dashboard/streamlit_app.py
Set API_URL to point at a different API address (Docker Compose sets it to http://api:8000).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
SAMPLES_DIR = Path(__file__).resolve().parent.parent / "app" / "sample_payloads"
RAW_FIELDS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
BATCH_LIMIT = 1000                      # maximum transactions per API batch request
FRAUD_COLOR, GENUINE_COLOR = "#f47230", "#257de0"

st.set_page_config(page_title="Fraud Risk Scoring", layout="wide")


# ---------------------------------------------------------------- API helpers
def api_get(path: str):
    response = requests.get(f"{API_URL}{path}", timeout=5)
    response.raise_for_status()
    return response.json()


def api_post(path: str, payload: dict):
    response = requests.post(f"{API_URL}{path}", json=payload, timeout=30)
    if response.status_code == 422:
        details = "; ".join(f"{d['loc'][-1]}: {d['msg']}" for d in response.json()["detail"])
        raise ValueError(f"The API rejected the input: {details}")
    response.raise_for_status()
    return response.json()


@st.cache_data
def load_manifest():
    return json.loads((SAMPLES_DIR / "manifest.json").read_text())


def load_sample(file_name: str) -> dict:
    return json.loads((SAMPLES_DIR / file_name).read_text())


def show_tier(tier: str, action: str):
    message = f"**{tier} risk**: {action}"
    {"High": st.error, "Medium": st.warning, "Low": st.success}[tier](message)


def factor_chart(factors: list[dict]):
    data = pd.DataFrame(factors)
    return (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=3, height=18)
        .encode(
            x=alt.X("contribution:Q", title="Contribution to the score (log-odds)"),
            y=alt.Y("feature:N", sort=alt.EncodingSortField("contribution", op="max", order="descending"), title=None),
            color=alt.Color("direction:N", title=None,
                            scale=alt.Scale(domain=["towards fraud", "towards genuine"], range=[FRAUD_COLOR, GENUINE_COLOR]),
                            legend=alt.Legend(orient="bottom")),
            tooltip=["feature", "contribution", "direction"],
        )
        .properties(height=220)
    )


# ---------------------------------------------------------------- sidebar: service status
st.sidebar.header("Scoring service")
st.sidebar.caption(f"API: `{API_URL}`")
try:
    health = api_get("/health")
    info = api_get("/model-info")
    st.sidebar.success(f"Connected. Model version {health['model_version']}")
    st.sidebar.markdown(
        f"**Alert threshold:** {info['thresholds']['alert']}  \n"
        f"**Review threshold:** {info['thresholds']['review']}"
    )
except requests.RequestException:
    st.sidebar.error("The scoring API is not reachable.")
    st.title("Fraud Risk Scoring")
    st.error(
        f"Could not reach the scoring API at `{API_URL}`. Start it with "
        "`uvicorn app.main:app --port 8000` (or `docker compose up`) and reload this page."
    )
    st.stop()

st.sidebar.info(
    "Decision support only. High and Medium risk tiers are recommendations for human review, "
    "not automatic decisions."
)

st.title("Fraud Risk Scoring")
st.caption("Scores card transactions with the XGBoost fraud model and explains each score.")

tab_single, tab_batch, tab_about = st.tabs(["Score a transaction", "Batch scoring", "About the model"])

# ---------------------------------------------------------------- tab 1: single transaction
with tab_single:
    manifest = load_manifest()
    titles = [m["title"] for m in manifest]
    choice = st.selectbox("Start from a sample transaction", titles,
                          help="Samples are real test-set transactions with known outcomes, including failure cases.")
    sample = manifest[titles.index(choice)]
    st.caption(f"{sample['description']} Known outcome: **{sample['actual_label']}**.")

    payload_text = st.text_area(
        "Transaction (JSON). Edit any value to see how the score changes.",
        value=json.dumps(load_sample(sample["file"]), indent=2),
        height=220,
        key=f"payload_{sample['file']}",
    )

    if st.button("Score transaction", type="primary"):
        try:
            payload = json.loads(payload_text)
            result = api_post("/predict", payload)
        except json.JSONDecodeError as err:
            st.error(f"The text is not valid JSON: {err}")
        except ValueError as err:
            st.error(str(err))
        except requests.RequestException as err:
            st.error(f"API request failed: {err}")
        else:
            col1, col2, col3 = st.columns(3)
            col1.metric("Fraud probability", f"{result['fraud_probability'] * 100:.2f}%")
            col2.metric("Risk tier", result["risk_tier"])
            col3.metric("API latency", f"{result['latency_ms']:.2f} ms")
            show_tier(result["risk_tier"], result["recommended_action"])

            unchanged = payload == load_sample(sample["file"])
            if unchanged:
                flagged = result["risk_tier"] != "Low"
                correct = flagged == (sample["actual_label"] == "Fraud")
                verdict = "correct" if correct else "a known failure case"
                st.markdown(f"Actual outcome: **{sample['actual_label']}**, so this prediction is **{verdict}**.")

            st.subheader("Why this score?")
            st.altair_chart(factor_chart(result["top_factors"]), width="stretch")
            st.caption("Orange features pushed the score towards fraud, blue towards genuine. "
                       "V1 to V28 are anonymised PCA components, so they have no business meaning.")
            with st.expander("Full API response"):
                st.json(result)

# ---------------------------------------------------------------- tab 2: batch scoring
with tab_batch:
    st.markdown(
        "Upload a CSV file with the columns `Time`, `V1` to `V28` and `Amount`. "
        "If it also contains the true label `Class`, the results are compared with it."
    )
    uploaded = st.file_uploader("Transactions CSV", type="csv")
    use_demo = st.button("Use the 5 sample transactions instead")

    batch_df = None
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
    elif use_demo:
        rows = [load_sample(m["file"]) | {"Class": int(m["actual_label"] == "Fraud")} for m in load_manifest()]
        batch_df = pd.DataFrame(rows)

    if batch_df is not None:
        missing = [c for c in RAW_FIELDS if c not in batch_df.columns]
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
        else:
            predictions = []
            progress = st.progress(0.0, text="Scoring...")
            try:
                for start in range(0, len(batch_df), BATCH_LIMIT):
                    chunk = batch_df.iloc[start:start + BATCH_LIMIT][RAW_FIELDS]
                    body = api_post("/predict/batch", {"transactions": chunk.to_dict(orient="records")})
                    predictions.extend(body["predictions"])
                    progress.progress(min(1.0, (start + BATCH_LIMIT) / len(batch_df)), text="Scoring...")
            except (ValueError, requests.RequestException) as err:
                st.error(str(err))
            else:
                progress.empty()
                results = batch_df.copy()
                results["fraud_probability"] = [p["fraud_probability"] for p in predictions]
                results["risk_tier"] = [p["risk_tier"] for p in predictions]
                results["top_factor"] = [p["top_factors"][0]["feature"] for p in predictions]

                counts = results["risk_tier"].value_counts()
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Transactions", f"{len(results):,}")
                c2.metric("High risk", f"{counts.get('High', 0):,}")
                c3.metric("Medium risk", f"{counts.get('Medium', 0):,}")
                c4.metric("Low risk", f"{counts.get('Low', 0):,}")

                if "Class" in results.columns:
                    st.subheader("Comparison with the true labels")
                    table = pd.crosstab(results["risk_tier"], results["Class"].map({0: "Genuine", 1: "Fraud"}))
                    st.dataframe(table.reindex(["High", "Medium", "Low"]).fillna(0).astype(int))

                st.subheader("Transactions, highest risk first")
                shown = ["risk_tier", "fraud_probability", "Amount", "Time", "top_factor"] + \
                        (["Class"] if "Class" in results.columns else [])
                st.dataframe(results.sort_values("fraud_probability", ascending=False)[shown],
                             width="stretch", hide_index=True)
                st.download_button("Download results as CSV", results.to_csv(index=False),
                                   file_name="fraud_scores.csv", mime="text/csv")

# ---------------------------------------------------------------- tab 3: about the model
with tab_about:
    st.subheader("Model")
    st.markdown(
        f"**{info['model_type']}**, version {info['model_version']}  \n"
        f"Trained on: {info['trained_on']}"
    )
    st.subheader("Risk tiers")
    st.table(pd.DataFrame({"Rule": info["risk_tiers"]}))
    st.subheader("Performance on the held-out test set")
    metrics = pd.DataFrame({"Value": info["test_metrics"]})
    st.table(metrics.style.format("{:.3f}"))
    st.subheader("Intended use")
    st.markdown(info["intended_use"])
    st.subheader("Limitations")
    st.markdown("\n".join(f"- {item}" for item in info["limitations"]))
