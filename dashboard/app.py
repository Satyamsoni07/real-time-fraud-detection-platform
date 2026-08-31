import json
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
import os


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Fraud Risk Intelligence Platform",
    page_icon="🔍",
    layout="centered"
)


# =========================================================
# CONFIGURATION
# =========================================================

PREDICT_API_URL = os.getenv(
    "PREDICT_API_URL",
    "http://127.0.0.1:8000/predict"
)

EXPLAIN_API_URL = os.getenv(
    "EXPLAIN_API_URL",
    "http://127.0.0.1:8000/explain"
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FRAUD_SAMPLE_PATH = (
    PROJECT_ROOT
    / "sample_data"
    / "fraud_example.json"
)


# =========================================================
# SESSION STATE
# =========================================================

if "last_transaction" not in st.session_state:
    st.session_state["last_transaction"] = None

if "last_prediction" not in st.session_state:
    st.session_state["last_prediction"] = None

if "last_explanation" not in st.session_state:
    st.session_state["last_explanation"] = None

if "last_source" not in st.session_state:
    st.session_state["last_source"] = None

if "demo_transaction_id" not in st.session_state:
    st.session_state["demo_transaction_id"] = None

if "demo_actual_class" not in st.session_state:
    st.session_state["demo_actual_class"] = None


# =========================================================
# HELPER FUNCTION 1
# CALL PREDICTION API
# =========================================================

def call_fraud_api(transaction):

    payload = {
        "transaction": transaction
    }

    try:

        response = requests.post(
            PREDICT_API_URL,
            json=payload,
            timeout=10
        )

        if response.status_code == 200:
            return response.json()

        st.error(
            f"API Error ({response.status_code}): "
            f"{response.text}"
        )

        return None

    except requests.exceptions.ConnectionError:

        st.error(
            "Could not connect to the Fraud Detection API. "
            "Please make sure FastAPI is running."
        )

        return None

    except requests.exceptions.Timeout:

        st.error(
            "The Fraud Detection API took too long to respond."
        )

        return None

    except requests.exceptions.RequestException as error:

        st.error(
            f"API communication error: {error}"
        )

        return None


# =========================================================
# HELPER FUNCTION 2
# CALL SHAP EXPLANATION API
# =========================================================

def call_explanation_api(transaction):

    payload = {
        "transaction": transaction
    }

    try:

        response = requests.post(
            EXPLAIN_API_URL,
            json=payload,
            timeout=30
        )

        if response.status_code == 200:
            return response.json()

        st.error(
            f"Explanation API Error "
            f"({response.status_code}): "
            f"{response.text}"
        )

        return None

    except requests.exceptions.ConnectionError:

        st.error(
            "Could not connect to the explanation API."
        )

        return None

    except requests.exceptions.Timeout:

        st.error(
            "The explanation API took too long to respond."
        )

        return None

    except requests.exceptions.RequestException as error:

        st.error(
            f"Explanation API communication error: {error}"
        )

        return None


# =========================================================
# HELPER FUNCTION 3
# DISPLAY SHAP EXPLANATION
# =========================================================

def display_explanation(explanation_result):

    # Get explanation list returned by FastAPI
    explanations = explanation_result["explanations"]

    # Convert explanation into DataFrame
    explanation_df = pd.DataFrame(
        explanations
    )

    # Rename columns for cleaner display
    explanation_df = explanation_df.rename(
        columns={
            "feature": "Feature",
            "feature_value": "Feature Value",
            "shap_value": "SHAP Impact",
            "direction": "Direction"
        }
    )


    # =====================================================
    # EXPLANATION HEADING
    # =====================================================

    st.subheader(
        "Why did the model make this prediction?"
    )

    st.write(
        "These features had the strongest influence "
        "on this transaction's prediction."
    )


    # =====================================================
    # SHAP IMPACT CHART
    # =====================================================

    st.write("### Feature Impact")

    chart_df = (
        explanation_df[
            ["Feature", "SHAP Impact"]
        ]
        .set_index("Feature")
    )

    st.bar_chart(
        chart_df,
        horizontal=True
    )

    st.caption(
        "Positive values push the prediction toward fraud. "
        "Negative values push it toward genuine."
    )


    # =====================================================
    # DETAILED TABLE
    # =====================================================

    st.write("### Detailed Explanation")

    st.dataframe(
        explanation_df,
        use_container_width=True,
        hide_index=True
    )


    # =====================================================
    # INTERPRETATION NOTES
    # =====================================================

    st.info(
        "Positive SHAP values push the prediction toward fraud, "
        "while negative SHAP values push it toward genuine."
    )

    st.caption(
        "SHAP values represent contributions in the model's "
        "raw-score space, not direct percentage changes "
        "in fraud probability."
    )

    st.caption(
        "Features such as C1, C4 and V187 are anonymized "
        "in the IEEE-CIS dataset, so their original business "
        "meanings are not publicly available."
    )

# =========================================================
# HELPER FUNCTION 4
# DISPLAY MODEL PREDICTION
# =========================================================

def display_prediction(result):

    fraud_percentage = (
        result["fraud_probability"] * 100
    )

    risk_score = result["risk_score"]

    risk_band = result["risk_band"]

    st.success(
        "Transaction analyzed successfully!"
    )

    # Main metrics
    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            label="Fraud Probability",
            value=f"{fraud_percentage:.2f}%"
        )

    with col2:

        st.metric(
            label="Risk Score",
            value=f"{risk_score:.2f} / 100"
        )

    # Risk meter
    st.write("### Risk Level")

    st.progress(
        int(round(risk_score))
    )

    st.caption(
        f"Current transaction risk score: "
        f"{risk_score:.2f} out of 100"
    )

    # Risk assessment
    st.subheader(
        "Risk Assessment"
    )

    st.write(
        f"**Risk Band:** {risk_band}"
    )

    if result["fraud_prediction"] == 1:
        prediction_text = "Fraud"
    else:
        prediction_text = "Genuine"

    st.write(
        f"**Model Decision:** {prediction_text}"
    )

    st.write(
        f"**Recommended Action:** "
        f"{result['recommended_action']}"
    )

    # Risk-specific message
    if risk_band == "Critical":

        st.error(
            "Critical-risk transaction detected. "
            "Immediate review is recommended."
        )

    elif risk_band == "High":

        st.warning(
            "High-risk transaction. "
            "Manual review is recommended."
        )

    elif risk_band == "Medium":

        st.info(
            "Medium-risk transaction. "
            "Enhanced monitoring is recommended."
        )

    else:

        st.success(
            "Low-risk transaction. "
            "Normal monitoring is sufficient."
        )


# =========================================================
# HELPER FUNCTION 5
# DISPLAY CURRENT ANALYSIS + EXPLANATION BUTTON
# =========================================================

def display_current_analysis(source):

    if (
        st.session_state["last_prediction"] is not None
        and st.session_state["last_source"] == source
    ):

        st.divider()

        st.subheader(
            "Transaction Analysis"
        )

        display_prediction(
            st.session_state["last_prediction"]
        )

        # Explain prediction button
        if st.button(
            "Explain Prediction",
            use_container_width=True,
            key=f"explain_{source}"
        ):

            with st.spinner(
                "Generating SHAP explanation..."
            ):

                explanation_result = call_explanation_api(
                    st.session_state["last_transaction"]
                )

            if explanation_result is not None:

                st.session_state["last_explanation"] = (
                    explanation_result
                )

        # Show saved explanation
        if st.session_state["last_explanation"] is not None:

            st.divider()

            display_explanation(
                st.session_state["last_explanation"]
            )


# =========================================================
# PAGE TITLE
# =========================================================

st.title(
    "Fraud Risk Intelligence Platform"
)

st.write(
    "Analyze transaction fraud risk using "
    "our trained machine learning system."
)

st.divider()


# =========================================================
# DEMO TRANSACTION SECTION
# =========================================================

st.subheader(
    "Demo Transactions"
)

st.write(
    "Try a real fraud transaction from the "
    "IEEE-CIS dataset."
)


if st.button(
    "Load Real Fraud Example",
    use_container_width=True
):

    try:

        with open(
            FRAUD_SAMPLE_PATH,
            "r"
        ) as file:

            demo_data = json.load(file)

        transaction = (
            demo_data["transaction"]
        )

        result = call_fraud_api(
            transaction
        )

        if result is not None:

            # Save transaction
            st.session_state["last_transaction"] = (
                transaction
            )

            # Save prediction
            st.session_state["last_prediction"] = (
                result
            )

            # Remember where prediction came from
            st.session_state["last_source"] = (
                "demo"
            )

            # Remove any old SHAP explanation
            st.session_state["last_explanation"] = (
                None
            )

            # Save demo information
            st.session_state["demo_transaction_id"] = (
                demo_data["transaction_id"]
            )

            st.session_state["demo_actual_class"] = (
                demo_data["actual_class"]
            )

    except FileNotFoundError:

        st.error(
            "Fraud demo JSON file was not found."
        )


# Show demo metadata after reruns too
if (
    st.session_state["last_source"] == "demo"
    and st.session_state["demo_transaction_id"]
    is not None
):

    st.write(
        f"**Transaction ID:** "
        f"{st.session_state['demo_transaction_id']}"
    )

    st.write(
        "**Actual Dataset Label:** Fraud"
    )


# Display demo prediction directly here
display_current_analysis(
    "demo"
)


# =========================================================
# MANUAL TRANSACTION SECTION
# =========================================================

st.divider()

st.subheader(
    "Manual Transaction Analysis"
)

st.write(
    "Enter transaction details below."
)


transaction_dt = st.number_input(
    "Transaction Time (seconds)",
    min_value=0.0,
    value=1000000.0,
    help=(
        "Elapsed transaction time used "
        "by the IEEE-CIS dataset."
    )
)

transaction_amt = st.number_input(
    "Transaction Amount",
    min_value=0.0,
    value=250.0
)

product_cd = st.selectbox(
    "Product Type",
    [
        "W",
        "C",
        "R",
        "H",
        "S"
    ]
)

card4 = st.selectbox(
    "Card Network",
    [
        "visa",
        "mastercard",
        "american express",
        "discover"
    ]
)

card6 = st.selectbox(
    "Card Type",
    [
        "debit",
        "credit"
    ]
)

device_type = st.selectbox(
    "Device Type",
    [
        "desktop",
        "mobile"
    ]
)


# =========================================================
# MANUAL ANALYZE BUTTON
# =========================================================

if st.button(
    "Analyze Transaction",
    use_container_width=True
):

    transaction = {
        "TransactionDT": transaction_dt,
        "TransactionAmt": transaction_amt,
        "ProductCD": product_cd,
        "card4": card4,
        "card6": card6,
        "DeviceType": device_type
    }

    result = call_fraud_api(
        transaction
    )

    if result is not None:

        st.session_state["last_transaction"] = (
            transaction
        )

        st.session_state["last_prediction"] = (
            result
        )

        st.session_state["last_source"] = (
            "manual"
        )

        # Clear previous SHAP result
        st.session_state["last_explanation"] = (
            None
        )


# Display manual result directly below manual section
display_current_analysis(
    "manual"
)