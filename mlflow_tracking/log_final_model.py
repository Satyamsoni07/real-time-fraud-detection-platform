from pathlib import Path

import joblib
import mlflow


# =========================================================
# PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "fraud_detection_artifacts.joblib"
)


# =========================================================
# MLFLOW CONFIGURATION
# =========================================================

mlflow.set_tracking_uri(
    f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
)

mlflow.set_experiment(
    "Fraud Detection Production Model"
)


# =========================================================
# LOAD SAVED PRODUCTION ARTIFACTS
# =========================================================

artifacts = joblib.load(
    MODEL_PATH
)

model = artifacts["model"]

fraud_threshold = artifacts[
    "fraud_threshold"
]


# =========================================================
# FINAL MODEL PARAMETERS
# =========================================================

model_params = {
    "model_type": "LightGBM",
    "n_estimators": 502,
    "learning_rate": 0.08986869904368738,
    "num_leaves": 59,
    "max_depth": 8,
    "min_child_samples": 114,
    "subsample": 0.9932183514035875,
    "subsample_freq": 1,
    "colsample_bytree": 0.7932193861418372,
    "reg_alpha": 4.3386749496900485,
    "reg_lambda": 0.006164585311786239,
    "decision_threshold": fraud_threshold
}


# =========================================================
# VALIDATION METRICS
# =========================================================

validation_metrics = {
    "validation_precision": 0.6891168599,
    "validation_recall": 0.5078895464,
    "validation_f1": 0.5847842543,
    "validation_roc_auc": 0.92735235,
    "validation_pr_auc": 0.61564870
}


# =========================================================
# FINAL UNTOUCHED TEST METRICS
# =========================================================

test_metrics = {
    "test_precision": 0.5979079498,
    "test_recall": 0.4635095686,
    "test_f1": 0.5221998904,
    "test_roc_auc": 0.9039785199,
    "test_pr_auc": 0.5368551740
}


# =========================================================
# CREATE MLFLOW RUN
# =========================================================

with mlflow.start_run(
    run_name="Optimized LightGBM - Production"
) as run:

    # -----------------------------------
    # Log model parameters
    # -----------------------------------

    mlflow.log_params(
        model_params
    )


    # -----------------------------------
    # Log validation metrics
    # -----------------------------------

    mlflow.log_metrics(
        validation_metrics
    )


    # -----------------------------------
    # Log final test metrics
    # -----------------------------------

    mlflow.log_metrics(
        test_metrics
    )


    # -----------------------------------
    # Add useful metadata tags
    # -----------------------------------

    mlflow.set_tags({
        "dataset": "IEEE-CIS Fraud Detection",
        "split_strategy": "Time-based 70/15/15",
        "primary_metric": "PR-AUC",
        "deployment_model": "true",
        "project_stage": "production"
    })


    # -----------------------------------
    # Save production artifact in MLflow
    # -----------------------------------

    mlflow.log_artifact(
        str(MODEL_PATH),
        artifact_path="production_model"
    )


    # -----------------------------------
    # Print run information
    # -----------------------------------

    print(
        "MLflow run logged successfully!"
    )

    print(
        "Run ID:",
        run.info.run_id
    )

    print(
        "Experiment ID:",
        run.info.experiment_id
    )