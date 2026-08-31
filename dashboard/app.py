import json
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Fraud Risk Intelligence Platform",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# CUSTOM STYLING
# =========================================================

st.markdown(
    """
    <style>

    /* Main container */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1400px;
    }

    /* Hero */
    .hero-card {
        padding: 2rem 2.2rem;
        border-radius: 18px;
        border: 1px solid rgba(128,128,128,0.20);
        margin-bottom: 1.5rem;
        background: linear-gradient(
            135deg,
            rgba(30, 80, 180, 0.10),
            rgba(120, 40, 180, 0.08)
        );
    }

    .hero-title {
        font-size: 2.5rem;
        font-weight: 750;
        margin-bottom: 0.35rem;
    }

    .hero-subtitle {
        font-size: 1.05rem;
        opacity: 0.82;
        line-height: 1.6;
    }

    /* Small information cards */
    .info-card {
        border: 1px solid rgba(128,128,128,0.20);
        border-radius: 14px;
        padding: 1rem 1.1rem;
        height: 100%;
    }

    .section-note {
        padding: 0.9rem 1rem;
        border-radius: 10px;
        border: 1px solid rgba(128,128,128,0.18);
        margin-bottom: 1rem;
    }

    /* Risk legend */
    .risk-scale {
        display: flex;
        gap: 8px;
        margin-top: 8px;
        margin-bottom: 10px;
    }

    .risk-segment {
        flex: 1;
        text-align: center;
        padding: 8px 4px;
        border-radius: 8px;
        border: 1px solid rgba(128,128,128,0.20);
        font-size: 0.82rem;
        font-weight: 600;
    }

    /* Hide Streamlit footer */
    footer {
        visibility: hidden;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# CONFIGURATION
# =========================================================

PREDICT_API_URL = os.getenv(
    "PREDICT_API_URL",
    "http://127.0.0.1:8000/predict",
)

EXPLAIN_API_URL = os.getenv(
    "EXPLAIN_API_URL",
    "http://127.0.0.1:8000/explain",
)

API_BASE_URL = PREDICT_API_URL.rsplit(
    "/predict",
    1,
)[0]

HEALTH_API_URL = (
    f"{API_BASE_URL}/health"
)

PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]

FRAUD_SAMPLE_PATH = (
    PROJECT_ROOT
    / "sample_data"
    / "fraud_example.json"
)


# =========================================================
# MODEL INFORMATION
# =========================================================

TEST_PR_AUC = 0.5369
TEST_ROC_AUC = 0.9040
TEST_PRECISION = 0.5979
TEST_RECALL = 0.4635

DECISION_THRESHOLD = 0.243938
DECISION_THRESHOLD_SCORE = (
    DECISION_THRESHOLD * 100
)


# =========================================================
# SESSION STATE
# =========================================================

SESSION_DEFAULTS = {
    "last_transaction": None,
    "last_prediction": None,
    "last_explanation": None,
    "last_source": None,
    "demo_transaction_id": None,
    "demo_actual_class": None,
}

for key, value in SESSION_DEFAULTS.items():

    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# API HEALTH CHECK
# =========================================================

@st.cache_data(ttl=30)
def check_api_health():

    try:

        response = requests.get(
            HEALTH_API_URL,
            timeout=5,
        )

        return (
            response.status_code == 200
        )

    except requests.RequestException:
        return False


# =========================================================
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
            timeout=15,
        )

        if response.status_code == 200:
            return response.json()

        st.error(
            f"Prediction API error "
            f"({response.status_code}): "
            f"{response.text}"
        )

        return None

    except requests.exceptions.ConnectionError:

        st.error(
            "Could not connect to the Fraud Detection API."
        )

    except requests.exceptions.Timeout:

        st.error(
            "The Fraud Detection API took too long to respond."
        )

    except requests.exceptions.RequestException as error:

        st.error(
            f"API communication error: {error}"
        )

    return None


# =========================================================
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
            timeout=30,
        )

        if response.status_code == 200:
            return response.json()

        st.error(
            f"Explanation API error "
            f"({response.status_code}): "
            f"{response.text}"
        )

        return None

    except requests.exceptions.ConnectionError:

        st.error(
            "Could not connect to the explanation API."
        )

    except requests.exceptions.Timeout:

        st.error(
            "The explanation API took too long to respond."
        )

    except requests.exceptions.RequestException as error:

        st.error(
            f"Explanation API communication error: {error}"
        )

    return None


# =========================================================
# DISPLAY RISK SCALE
# =========================================================

def display_risk_scale():

    st.markdown(
        """
        <div class="risk-scale">
            <div class="risk-segment">
                Low<br>&lt; 12.20
            </div>
            <div class="risk-segment">
                Medium<br>12.20 – 24.39
            </div>
            <div class="risk-segment">
                High<br>24.39 – 48.79
            </div>
            <div class="risk-segment">
                Critical<br>≥ 48.79
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# DISPLAY MODEL PREDICTION
# =========================================================

def display_prediction(result):

    fraud_percentage = (
        result["fraud_probability"]
        * 100
    )

    risk_score = result[
        "risk_score"
    ]

    risk_band = result[
        "risk_band"
    ]

    prediction_text = (
        "Fraud"
        if result[
            "fraud_prediction"
        ] == 1
        else "Genuine"
    )

    st.success(
        "Transaction analyzed successfully."
    )

    # -----------------------------------------------------
    # MAIN RESULT CARDS
    # -----------------------------------------------------

    col1, col2, col3, col4 = (
        st.columns(4)
    )

    with col1:

        st.metric(
            "Fraud Risk Estimate",
            f"{fraud_percentage:.2f}%",
        )

    with col2:

        st.metric(
            "Risk Score",
            f"{risk_score:.2f}",
        )

    with col3:

        st.metric(
            "Risk Band",
            risk_band,
        )

    with col4:

        st.metric(
            "Model Decision",
            prediction_text,
        )

    st.write("")

    # -----------------------------------------------------
    # RISK METER
    # -----------------------------------------------------

    st.markdown(
        "### Risk Profile"
    )

    st.progress(
        min(
            100,
            max(
                0,
                int(
                    round(
                        risk_score
                    )
                ),
            ),
        )
    )

    st.caption(
        f"Risk score: {risk_score:.2f}/100 "
        f"• Classification threshold: "
        f"{DECISION_THRESHOLD_SCORE:.2f}/100"
    )

    display_risk_scale()

    # -----------------------------------------------------
    # ACTION
    # -----------------------------------------------------

    st.markdown(
        "### Recommended Decision"
    )

    st.markdown(
        f"""
        <div class="info-card">
            <b>Recommended Action</b><br><br>
            {result["recommended_action"]}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    # -----------------------------------------------------
    # RISK MESSAGE
    # -----------------------------------------------------

    if risk_band == "Critical":

        st.error(
            "Critical-risk transaction detected. "
            "Immediate review or step-up verification "
            "is recommended."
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
# DISPLAY SHAP EXPLANATION
# =========================================================

def display_explanation(
    explanation_result
):

    explanations = (
        explanation_result[
            "explanations"
        ]
    )

    explanation_df = pd.DataFrame(
        explanations
    )

    explanation_df = (
        explanation_df.rename(
            columns={
                "feature": "Feature",
                "feature_value":
                    "Feature Value",
                "shap_value":
                    "SHAP Impact",
                "direction":
                    "Direction",
            }
        )
    )

    st.markdown(
        "## Explainability"
    )

    st.write(
        "The following features had the "
        "strongest influence on this "
        "transaction's model score."
    )

    # -----------------------------------------------------
    # SHAP CHART
    # -----------------------------------------------------

    st.markdown(
        "### Top Feature Impacts"
    )

    chart_df = (
        explanation_df[
            [
                "Feature",
                "SHAP Impact",
            ]
        ]
        .set_index(
            "Feature"
        )
        .sort_values(
            "SHAP Impact"
        )
    )

    st.bar_chart(
        chart_df,
        horizontal=True,
    )

    st.caption(
        "Positive SHAP values push the model "
        "toward fraud; negative values push "
        "the model toward genuine behavior."
    )

    # -----------------------------------------------------
    # POSITIVE / NEGATIVE FACTORS
    # -----------------------------------------------------

    fraud_drivers = (
        explanation_df[
            explanation_df[
                "SHAP Impact"
            ] > 0
        ]
        .sort_values(
            "SHAP Impact",
            ascending=False,
        )
    )

    genuine_drivers = (
        explanation_df[
            explanation_df[
                "SHAP Impact"
            ] < 0
        ]
        .sort_values(
            "SHAP Impact",
            ascending=True,
        )
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            "### Factors Increasing Risk"
        )

        if fraud_drivers.empty:

            st.caption(
                "No positive SHAP drivers "
                "among the returned features."
            )

        else:

            st.dataframe(
                fraud_drivers[
                    [
                        "Feature",
                        "Feature Value",
                        "SHAP Impact",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

    with col2:

        st.markdown(
            "### Factors Reducing Risk"
        )

        if genuine_drivers.empty:

            st.caption(
                "No negative SHAP drivers "
                "among the returned features."
            )

        else:

            st.dataframe(
                genuine_drivers[
                    [
                        "Feature",
                        "Feature Value",
                        "SHAP Impact",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

    # -----------------------------------------------------
    # FULL EXPLANATION
    # -----------------------------------------------------

    with st.expander(
        "View detailed SHAP explanation"
    ):

        st.dataframe(
            explanation_df,
            use_container_width=True,
            hide_index=True,
        )

        st.info(
            "SHAP impact measures how strongly "
            "a feature moves the model output "
            "toward fraud or genuine behavior."
        )

        st.caption(
            "SHAP values are contributions in "
            "the model's raw-score space, not "
            "direct percentage-point changes "
            "in fraud probability."
        )

        st.caption(
            "Many IEEE-CIS variables are "
            "anonymized. Their business meaning "
            "is therefore not inferred."
        )


# =========================================================
# DISPLAY CURRENT ANALYSIS
# =========================================================

def display_current_analysis(
    source
):

    if (
        st.session_state[
            "last_prediction"
        ] is not None
        and st.session_state[
            "last_source"
        ] == source
    ):

        st.divider()

        st.markdown(
            "## Transaction Analysis"
        )

        display_prediction(
            st.session_state[
                "last_prediction"
            ]
        )

        st.write("")

        if st.button(
            "🔎 Explain Prediction with SHAP",
            use_container_width=True,
            key=f"explain_{source}",
            type="secondary",
        ):

            with st.spinner(
                "Generating SHAP explanation..."
            ):

                explanation_result = (
                    call_explanation_api(
                        st.session_state[
                            "last_transaction"
                        ]
                    )
                )

            if (
                explanation_result
                is not None
            ):

                st.session_state[
                    "last_explanation"
                ] = (
                    explanation_result
                )

        if (
            st.session_state[
                "last_explanation"
            ]
            is not None
        ):

            st.divider()

            display_explanation(
                st.session_state[
                    "last_explanation"
                ]
            )


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.title(
        "🛡️ Fraud Intelligence"
    )

    st.caption(
        "Production ML demonstration"
    )

    st.divider()

    api_healthy = (
        check_api_health()
    )

    st.subheader(
        "System Status"
    )

    if api_healthy:

        st.success(
            "API Online"
        )

    else:

        st.error(
            "API Unavailable"
        )

    st.write(
        "**Model:** LightGBM"
    )

    st.write(
        "**Serving:** FastAPI"
    )

    st.write(
        "**Explainability:** SHAP"
    )

    st.write(
        "**Deployment:** Railway"
    )

    st.divider()

    st.subheader(
        "Final Test Performance"
    )

    metric_col1, metric_col2 = (
        st.columns(2)
    )

    with metric_col1:

        st.metric(
            "PR-AUC",
            f"{TEST_PR_AUC:.3f}",
        )

        st.metric(
            "Precision",
            f"{TEST_PRECISION:.1%}",
        )

    with metric_col2:

        st.metric(
            "ROC-AUC",
            f"{TEST_ROC_AUC:.3f}",
        )

        st.metric(
            "Recall",
            f"{TEST_RECALL:.1%}",
        )

    st.caption(
        "Final untouched chronological "
        "test-period metrics."
    )


# =========================================================
# HERO SECTION
# =========================================================

st.markdown(
    """
<div class="hero-card">
<div class="hero-title">
🛡️ Real-Time Fraud Risk Intelligence
</div>
<div class="hero-subtitle">
Production-oriented machine learning platform for transaction fraud detection,
risk scoring, decision intelligence and SHAP explainability.
</div>
</div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# TOP MODEL SUMMARY
# =========================================================

top1, top2, top3, top4 = (
    st.columns(4)
)

with top1:

    st.metric(
        "Model",
        "LightGBM",
    )

with top2:

    st.metric(
        "Test PR-AUC",
        f"{TEST_PR_AUC:.3f}",
    )

with top3:

    st.metric(
        "Test ROC-AUC",
        f"{TEST_ROC_AUC:.3f}",
    )

with top4:

    st.metric(
        "Decision Threshold",
        f"{DECISION_THRESHOLD:.3f}",
    )

st.write("")


# =========================================================
# MAIN TABS
# =========================================================

demo_tab, manual_tab, model_tab = (
    st.tabs(
        [
            "🚨 Known Fraud Demo",
            "🧾 Manual Analysis",
            "📊 Model Overview",
        ]
    )
)


# =========================================================
# DEMO TAB
# =========================================================

with demo_tab:

    st.markdown(
        "## Known Fraud Transaction Demo"
    )

    st.write(
        "Run a real fraudulent transaction "
        "from the IEEE-CIS dataset through "
        "the complete production pipeline."
    )

    st.info(
        "This demo uses a full 432-feature "
        "transaction, making it the best way "
        "to evaluate the end-to-end system."
    )

    if st.button(
        "🚨 Load & Analyze Known Fraud Example",
        use_container_width=True,
        type="primary",
        key="load_fraud_demo",
    ):

        try:

            with open(
                FRAUD_SAMPLE_PATH,
                "r",
                encoding="utf-8",
            ) as file:

                demo_data = (
                    json.load(
                        file
                    )
                )

            transaction = (
                demo_data[
                    "transaction"
                ]
            )

            with st.spinner(
                "Analyzing known fraud transaction..."
            ):

                result = (
                    call_fraud_api(
                        transaction
                    )
                )

            if result is not None:

                st.session_state[
                    "last_transaction"
                ] = transaction

                st.session_state[
                    "last_prediction"
                ] = result

                st.session_state[
                    "last_source"
                ] = "demo"

                st.session_state[
                    "last_explanation"
                ] = None

                st.session_state[
                    "demo_transaction_id"
                ] = (
                    demo_data[
                        "transaction_id"
                    ]
                )

                st.session_state[
                    "demo_actual_class"
                ] = (
                    demo_data[
                        "actual_class"
                    ]
                )

        except FileNotFoundError:

            st.error(
                "Fraud demo JSON file was not found."
            )

    if (
        st.session_state[
            "last_source"
        ] == "demo"
        and st.session_state[
            "demo_transaction_id"
        ] is not None
    ):

        st.write("")

        meta1, meta2 = (
            st.columns(2)
        )

        with meta1:

            st.metric(
                "Transaction ID",
                str(
                    st.session_state[
                        "demo_transaction_id"
                    ]
                ),
            )

        with meta2:

            actual_label = (
                "Fraud"
                if st.session_state[
                    "demo_actual_class"
                ] == 1
                else "Genuine"
            )

            st.metric(
                "Actual Dataset Label",
                actual_label,
            )

    display_current_analysis(
        "demo"
    )


# =========================================================
# MANUAL TAB
# =========================================================

with manual_tab:

    st.markdown(
        "## Manual Transaction Analysis"
    )

    st.write(
        "Enter selected transaction attributes "
        "to demonstrate the real-time API workflow."
    )

    st.warning(
        "Manual mode supplies only a small subset "
        "of the full 432 raw model features. "
        "It is intended as an API demonstration "
        "rather than a complete transaction assessment."
    )

    input_col1, input_col2 = (
        st.columns(2)
    )

    with input_col1:

        transaction_dt = (
            st.number_input(
                "Transaction Time (seconds)",
                min_value=0.0,
                value=1000000.0,
                help=(
                    "Elapsed transaction time "
                    "used by the IEEE-CIS dataset."
                ),
            )
        )

        transaction_amt = (
            st.number_input(
                "Transaction Amount",
                min_value=0.0,
                value=250.0,
            )
        )

        product_cd = (
            st.selectbox(
                "Product Type",
                [
                    "W",
                    "C",
                    "R",
                    "H",
                    "S",
                ],
            )
        )

    with input_col2:

        card4 = (
            st.selectbox(
                "Card Network",
                [
                    "visa",
                    "mastercard",
                    "american express",
                    "discover",
                ],
            )
        )

        card6 = (
            st.selectbox(
                "Card Type",
                [
                    "debit",
                    "credit",
                ],
            )
        )

        device_type = (
            st.selectbox(
                "Device Type",
                [
                    "desktop",
                    "mobile",
                ],
            )
        )

    st.write("")

    if st.button(
        "🔍 Analyze Transaction",
        use_container_width=True,
        type="primary",
        key="manual_analyze",
    ):

        transaction = {
            "TransactionDT":
                transaction_dt,
            "TransactionAmt":
                transaction_amt,
            "ProductCD":
                product_cd,
            "card4":
                card4,
            "card6":
                card6,
            "DeviceType":
                device_type,
        }

        with st.spinner(
            "Analyzing transaction..."
        ):

            result = call_fraud_api(
                transaction
            )

        if result is not None:

            st.session_state[
                "last_transaction"
            ] = transaction

            st.session_state[
                "last_prediction"
            ] = result

            st.session_state[
                "last_source"
            ] = "manual"

            st.session_state[
                "last_explanation"
            ] = None

    display_current_analysis(
        "manual"
    )


# =========================================================
# MODEL OVERVIEW TAB
# =========================================================

with model_tab:

    st.markdown(
        "## Production Model Overview"
    )

    st.write(
        "The deployed classifier is an "
        "Optuna-tuned LightGBM model selected "
        "using chronological validation."
    )

    # -----------------------------------------------------
    # PERFORMANCE
    # -----------------------------------------------------

    st.markdown(
        "### Final Test Performance"
    )

    perf1, perf2, perf3, perf4 = (
        st.columns(4)
    )

    with perf1:

        st.metric(
            "PR-AUC",
            f"{TEST_PR_AUC:.4f}",
        )

    with perf2:

        st.metric(
            "ROC-AUC",
            f"{TEST_ROC_AUC:.4f}",
        )

    with perf3:

        st.metric(
            "Precision",
            f"{TEST_PRECISION:.2%}",
        )

    with perf4:

        st.metric(
            "Recall",
            f"{TEST_RECALL:.2%}",
        )

    st.caption(
        "Metrics are from the final untouched "
        "chronological 15% test period."
    )

    st.divider()

    # -----------------------------------------------------
    # RISK BANDS
    # -----------------------------------------------------

    st.markdown(
        "### Operational Risk Bands"
    )

    risk_table = pd.DataFrame(
        {
            "Risk Band": [
                "Low",
                "Medium",
                "High",
                "Critical",
            ],
            "Risk Score": [
                "< 12.20",
                "12.20 – 24.39",
                "24.39 – 48.79",
                "≥ 48.79",
            ],
            "Recommended Action": [
                "Approve / Normal Monitoring",
                "Enhanced Monitoring",
                "Manual Review",
                (
                    "Immediate Review / "
                    "Step-up Verification"
                ),
            ],
        }
    )

    st.dataframe(
        risk_table,
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    # -----------------------------------------------------
    # ARCHITECTURE
    # -----------------------------------------------------

    st.markdown(
        "### Production Architecture"
    )

    st.code(
        """
User / Recruiter
       ↓
Streamlit Dashboard
       ↓
FastAPI REST Service
       ↓
Production Preprocessing
       ↓
Tuned LightGBM
       ↓
Risk Score + Risk Band
       ↓
SHAP Explainability
        """.strip()
    )

    st.divider()

    # -----------------------------------------------------
    # SYSTEM CAPABILITIES
    # -----------------------------------------------------

    st.markdown(
        "### Engineering Components"
    )

    component_col1, component_col2 = (
        st.columns(2)
    )

    with component_col1:

        st.markdown(
            """
            **Machine Learning**
            - IEEE-CIS fraud dataset
            - Time-based validation
            - LightGBM
            - Optuna tuning
            - Threshold optimization
            - SHAP explainability
            """
        )

    with component_col2:

        st.markdown(
            """
            **MLOps / Production**
            - FastAPI
            - Streamlit
            - MLflow
            - Pytest
            - Docker & Compose
            - Railway deployment
            - PSI drift monitoring
            """
        )

    st.info(
        "This application is designed as a "
        "risk-prioritization system. Model outputs "
        "should support review decisions rather than "
        "serve as an automatic guarantee of fraud."
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "Real-Time Fraud Detection & Risk Intelligence Platform "
    "• LightGBM • FastAPI • SHAP • Docker • Railway"
)