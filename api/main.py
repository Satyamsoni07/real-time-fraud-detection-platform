import logging
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.inference import (
    predict_fraud,
    explain_transaction
)


# =========================================================
# LOGGING CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

LOG_DIR = PROJECT_ROOT / "logs"

LOG_DIR.mkdir(
    exist_ok=True
)

LOG_FILE = LOG_DIR / "fraud_api.log"


# Create logger
logger = logging.getLogger(
    "fraud_api"
)

logger.setLevel(
    logging.INFO
)


# Prevent duplicate handlers during Uvicorn reload
if not logger.handlers:

    file_handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=1_000_000,
        backupCount=3,
        encoding="utf-8"
    )

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    file_handler.setFormatter(
        formatter
    )

    logger.addHandler(
        file_handler
    )


logger.info(
    "Fraud Detection API started successfully."
)


# =========================================================
# CREATE FASTAPI APPLICATION
# =========================================================

app = FastAPI(
    title="Fraud Detection API",
    description=(
        "Real-time fraud prediction, risk scoring "
        "and SHAP-based explanation service."
    ),
    version="1.0"
)


# =========================================================
# REQUEST MODELS
# =========================================================

class TransactionData(BaseModel):

    # Allow all additional IEEE-CIS features
    model_config = ConfigDict(
        extra="allow"
    )

    # Required fields
    TransactionDT: float = Field(
        ge=0
    )

    TransactionAmt: float = Field(
        ge=0
    )


class TransactionRequest(BaseModel):

    transaction: TransactionData


# =========================================================
# PREDICTION RESPONSE MODEL
# =========================================================

class PredictionResponse(BaseModel):

    fraud_probability: float

    risk_score: float

    risk_band: str

    fraud_prediction: int

    recommended_action: str


# =========================================================
# SHAP RESPONSE MODELS
# =========================================================

class ExplanationItem(BaseModel):

    feature: str

    feature_value: float

    shap_value: float

    direction: str


class ExplanationResponse(BaseModel):

    explanations: list[ExplanationItem]


# =========================================================
# HEALTH ENDPOINT
# =========================================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "message": "Fraud Detection API is running"
    }


# =========================================================
# FRAUD PREDICTION ENDPOINT
# =========================================================

@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict_transaction(
    request: TransactionRequest
):

    # Start measuring request time
    start_time = time.perf_counter()

    try:

        # -----------------------------------
        # Convert validated request to dict
        # -----------------------------------

        transaction_dict = (
            request.transaction.model_dump()
        )


        # -----------------------------------
        # Convert transaction to DataFrame
        # -----------------------------------

        raw_transaction = pd.DataFrame(
            [transaction_dict]
        )


        # -----------------------------------
        # Run fraud prediction pipeline
        # -----------------------------------

        result = predict_fraud(
            raw_transaction
        )

        row = result.iloc[0]


        # -----------------------------------
        # Prepare response values
        # -----------------------------------

        fraud_probability = float(
            row["Fraud_Probability"]
        )

        risk_score = float(
            row["Risk_Score"]
        )

        risk_band = str(
            row["Risk_Band"]
        )

        fraud_prediction = int(
            row["Fraud_Prediction"]
        )

        recommended_action = str(
            row["Recommended_Action"]
        )


        # -----------------------------------
        # Calculate latency
        # -----------------------------------

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000


        # -----------------------------------
        # Log successful prediction
        # -----------------------------------

        logger.info(
            "Prediction | "
            f"risk_score={risk_score:.2f} | "
            f"risk_band={risk_band} | "
            f"prediction={fraud_prediction} | "
            f"latency_ms={latency_ms:.2f}"
        )


        # -----------------------------------
        # Return prediction response
        # -----------------------------------

        return {
            "fraud_probability":
                fraud_probability,

            "risk_score":
                risk_score,

            "risk_band":
                risk_band,

            "fraud_prediction":
                fraud_prediction,

            "recommended_action":
                recommended_action
        }


    # -----------------------------------
    # Handle unexpected errors
    # -----------------------------------

    except Exception:

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        logger.exception(
            "Prediction failed | "
            f"latency_ms={latency_ms:.2f}"
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "An internal error occurred while "
                "processing the transaction."
            )
        )


# =========================================================
# SHAP EXPLANATION ENDPOINT
# =========================================================

@app.post(
    "/explain",
    response_model=ExplanationResponse
)
def explain_prediction(
    request: TransactionRequest
):

    # Measure explanation latency separately
    start_time = time.perf_counter()

    try:

        # -----------------------------------
        # Convert validated request to dict
        # -----------------------------------

        transaction_dict = (
            request.transaction.model_dump()
        )


        # -----------------------------------
        # Convert transaction to DataFrame
        # -----------------------------------

        raw_transaction = pd.DataFrame(
            [transaction_dict]
        )


        # -----------------------------------
        # Generate top 10 SHAP explanations
        # -----------------------------------

        explanations = explain_transaction(
            raw_transaction,
            top_n=10
        )


        # -----------------------------------
        # Calculate explanation latency
        # -----------------------------------

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000


        # -----------------------------------
        # Log successful explanation
        # -----------------------------------

        logger.info(
            "SHAP explanation | "
            f"features_returned={len(explanations)} | "
            f"latency_ms={latency_ms:.2f}"
        )


        # -----------------------------------
        # Return SHAP explanation
        # -----------------------------------

        return {
            "explanations": explanations
        }


    # -----------------------------------
    # Handle SHAP errors
    # -----------------------------------

    except Exception:

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        logger.exception(
            "SHAP explanation failed | "
            f"latency_ms={latency_ms:.2f}"
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "An internal error occurred while "
                "generating the prediction explanation."
            )
        )