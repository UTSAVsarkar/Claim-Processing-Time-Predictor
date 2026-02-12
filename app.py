import streamlit as st
import pandas as pd
import numpy as np
import math

st.set_page_config(page_title="Claim Processing Time Predictor", layout="wide")

st.title("🏢 Claim Processing Time Predictor")

# ==========================================================
# 1️⃣ SYNTHETIC DATA (~100 rows)
# ==========================================================

np.random.seed(42)

claim_types = ["Health", "Auto", "Property"]
data = []

for i in range(100):
    claim_type = np.random.choice(claim_types)
    claim_amount = np.random.randint(500, 200000)
    fraud_score = np.random.uniform(0, 1)
    document_completeness = np.random.randint(60, 100)
    tenure = np.random.randint(0, 20)
    investigation = np.random.choice(["Yes", "No"])

    base_days = 5
    processing_days = (
        base_days
        + claim_amount / 50000
        + fraud_score * 8
        + (100 - document_completeness) / 15
        + (5 if investigation == "Yes" else 0)
        - tenure * 0.1
    )

    data.append([
        i,
        claim_type,
        claim_amount,
        round(fraud_score,2),
        document_completeness,
        tenure,
        investigation,
        round(processing_days)
    ])

df = pd.DataFrame(data, columns=[
    "claim_id",
    "claim_type",
    "claim_amount",
    "fraud_score",
    "document_completeness",
    "customer_tenure",
    "investigation_flag",
    "actual_processing_days"
])

# ==========================================================
# 2️⃣ SIDEBAR INPUTS
# ==========================================================

st.sidebar.header("📝 Claim Inputs")

claim_type = st.sidebar.selectbox("Claim Type", claim_types)
claim_amount = st.sidebar.number_input("Claim Amount ($)", 500, 1000000, 25000)
fraud_score = st.sidebar.slider("Fraud Risk Score", 0.0, 1.0, 0.3)
document_completeness = st.sidebar.slider("Document Completeness (%)", 0, 100, 85)
customer_tenure = st.sidebar.slider("Customer Tenure (years)", 0, 30, 5)
investigation = st.sidebar.selectbox("Investigation Required", ["Yes", "No"])

run_button = st.sidebar.button("🔍 Predict Processing Time")

# ==========================================================
# 3️⃣ MAIN PREDICTION AREA
# ==========================================================

tab1, tab2 = st.tabs(["📊 Prediction", "⚙️ MLOps Panel"])

with tab1:

    if run_button:

        # RULE-BASED MODEL
        base_days = 5

        predicted_days = (
            base_days
            + claim_amount / 50000
            + fraud_score * 8
            + (100 - document_completeness) / 15
            + (5 if investigation == "Yes" else 0)
            - customer_tenure * 0.1
        )

        predicted_days = max(2, round(predicted_days))

        # SLA Risk
        if predicted_days > 20:
            risk = "🔴 High SLA Risk"
            risk_level = 0.9
        elif predicted_days > 12:
            risk = "🟡 Medium Risk"
            risk_level = 0.6
        else:
            risk = "🟢 Low Risk"
            risk_level = 0.3

        # KPI CARDS
        col1, col2, col3 = st.columns(3)

        col1.metric("Predicted Resolution Time (Days)", predicted_days)
        col2.metric("Claim Amount ($)", claim_amount)
        col3.metric("SLA Risk Level", risk)

        st.markdown("### SLA Risk Probability")
        st.progress(risk_level)

        st.markdown("---")

        st.subheader("📘 Explanation")
        st.write(
            f"The resolution time is influenced by claim amount (${claim_amount}), "
            f"fraud risk ({fraud_score}), and document completeness ({document_completeness}%). "
            f"Investigation requirement adds additional processing overhead."
        )

        st.subheader("📌 Recommended Action")

        if "High" in risk:
            st.warning("Assign senior adjuster and prioritize documentation review.")
        elif "Medium" in risk:
            st.info("Monitor claim and ensure document completeness.")
        else:
            st.success("Standard processing queue is sufficient.")

        st.markdown("---")
        st.subheader("📊 Sample Historical Data")
        st.dataframe(df.head())

with tab2:

    st.subheader("🔍 Validation Checks")

    if claim_amount < 500:
        st.error("Claim amount too low.")
    else:
        st.success("✔ Claim amount valid")

    if fraud_score < 0 or fraud_score > 1:
        st.error("Fraud score must be 0–1")
    else:
        st.success("✔ Fraud score valid")

    if document_completeness < 0 or document_completeness > 100:
        st.error("Invalid document completeness")
    else:
        st.success("✔ Document completeness valid")

    st.markdown("---")

    st.subheader("📦 Model Version & Changelog")

    st.write("**Version:** v1.0 (Rule-Based Baseline)")
    st.write("**Last Updated:** Feb 2026")
    st.write("**Owner:** Claims Analytics Team")

    changelog = pd.DataFrame({
        "Version": ["v1.0"],
        "Change": ["Initial SLA risk + time prediction logic deployed"]
    })

    st.table(changelog)

    st.markdown("---")

    st.subheader("📊 Monitoring & Retraining Trigger")

    avg_actual = df["actual_processing_days"].mean()

    st.metric("Historical Avg Processing Time (Days)", round(avg_actual,2))

    if avg_actual > 18:
        st.warning("⚠ Rising processing trend → Model recalibration needed")
    else:
        st.success("✔ Processing time stable")

    st.markdown("""
    **Monitor:**
    - Mean Absolute Error (MAE)
    - SLA breach %
    - Claim amount distribution drift
    - Fraud score trend

    **Retrain If:**
    - MAE > 5 days
    - SLA breaches increase > 10%
    - New claim type introduced
    """)

    st.markdown("---")

    st.subheader("🎯 Success Metric")

    st.write("""
    **Primary Goal:**  
    Reduce SLA breach rate by 15%.

    **Secondary Goals:**  
    - Maintain MAE < 3 days  
    - Improve adjuster allocation efficiency by 10%  
    """)
