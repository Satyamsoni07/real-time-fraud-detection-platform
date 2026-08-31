
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.sparse import csr_matrix, hstack
import shap


# ---------------------------------------
# Load model and preprocessing artifacts
# ---------------------------------------

MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "fraud_detection_artifacts.joblib"
)

artifacts = joblib.load(MODEL_PATH)

model = artifacts["model"]
ohe = artifacts["ohe"]

numerical_medians = artifacts["numerical_medians"]
frequency_maps = artifacts["frequency_maps"]

num_cols = artifacts["num_cols"]
low_card_cols = artifacts["low_card_cols"]
high_card_cols = artifacts["high_card_cols"]

base_cols = artifacts["base_cols"]
raw_feature_cols = artifacts["raw_feature_cols"]
feature_names = artifacts["feature_names"]

fraud_threshold = artifacts["fraud_threshold"]
risk_action_map = artifacts["risk_action_map"]

# ---------------------------------------
# SHAP explainer
# ---------------------------------------

shap_explainer = shap.TreeExplainer(model)


# ---------------------------------------
# Preprocessing
# ---------------------------------------

def preprocess_transactions(raw_data):

    df = raw_data.copy()

    # Match training schema
    df = df.reindex(columns=raw_feature_cols)

    # Feature engineering
    df["TransactionDay"] = df["TransactionDT"] // 86400

    df["TransactionHour"] = (
        (df["TransactionDT"] % 86400) // 3600
    )

    df["DeviceInfo_missing"] = (
        df["DeviceInfo"].isna().astype(int)
    )

    df["MissingCount"] = df.isna().sum(axis=1)

    # Numerical missing values
    df[num_cols] = df[num_cols].fillna(
        numerical_medians
    )

    # Categorical missing values
    categorical_cols = low_card_cols + high_card_cols

    for col in categorical_cols:
        df[col] = (
            df[col]
            .astype("object")
            .fillna("Missing")
        )

    # Frequency encoding
    high_encoded = pd.DataFrame(index=df.index)

    for col in high_card_cols:
        high_encoded[col] = (
            df[col]
            .map(frequency_maps[col])
            .fillna(0)
            .astype("float32")
        )

    # Numerical + frequency features
    base_data = pd.concat(
        [
            df[num_cols].astype("float32"),
            high_encoded
        ],
        axis=1
    )

    base_sparse = csr_matrix(
        base_data[base_cols].to_numpy(dtype="float32")
    )

    # One-hot encoding
    ohe_data = ohe.transform(
        df[low_card_cols]
    )

    # Final 497 features
    final_data = hstack(
        [base_sparse, ohe_data],
        format="csr"
    )

    return final_data


# ---------------------------------------
# Prediction
# ---------------------------------------

def predict_fraud(raw_data):

    X = preprocess_transactions(raw_data)

    fraud_probability = model.predict_proba(X)[:, 1]

    risk_score = fraud_probability * 100

    threshold_score = fraud_threshold * 100

    def assign_band(score):

        if score < threshold_score / 2:
            return "Low"

        elif score < threshold_score:
            return "Medium"

        elif score < threshold_score * 2:
            return "High"

        else:
            return "Critical"

    risk_band = [
        assign_band(score)
        for score in risk_score
    ]

    fraud_prediction = (
        fraud_probability >= fraud_threshold
    ).astype(int)

    recommended_action = [
        risk_action_map[band]
        for band in risk_band
    ]

    return pd.DataFrame({
        "Fraud_Probability": fraud_probability,
        "Risk_Score": risk_score,
        "Risk_Band": risk_band,
        "Fraud_Prediction": fraud_prediction,
        "Recommended_Action": recommended_action
    })

def explain_transaction(raw_data, top_n=10):

    # ---------------------------------------
    # 1. Apply the exact same preprocessing
    # ---------------------------------------

    X = preprocess_transactions(raw_data)


    # ---------------------------------------
    # 2. Convert one transaction to dense form
    # ---------------------------------------

    X_dense = X.toarray()


    # ---------------------------------------
    # 3. Calculate SHAP values
    # ---------------------------------------

    shap_output = shap_explainer(
        X_dense
    )

    values = np.asarray(
        shap_output.values
    )


    # ---------------------------------------
    # 4. Handle SHAP output shape
    # ---------------------------------------

    if values.ndim == 3:

        # Binary classification positive class
        transaction_shap = values[0, :, 1]

    else:

        transaction_shap = values[0]


    # ---------------------------------------
    # 5. Get processed feature values
    # ---------------------------------------

    transaction_values = X_dense[0]


    # ---------------------------------------
    # 6. Find strongest features
    # ---------------------------------------

    top_indices = np.argsort(
        np.abs(transaction_shap)
    )[::-1][:top_n]


    # ---------------------------------------
    # 7. Build human-readable explanation
    # ---------------------------------------

    explanations = []

    for index in top_indices:

        shap_value = float(
            transaction_shap[index]
        )

        explanations.append({
            "feature": feature_names[index],

            "feature_value": float(
                transaction_values[index]
            ),

            "shap_value": shap_value,

            "direction": (
                "Toward Fraud"
                if shap_value > 0
                else "Toward Genuine"
            )
        })


    return explanations
