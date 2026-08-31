<div align="center">

# 🛡️ Real-Time Fraud Detection & Risk Intelligence Platform

**An end-to-end machine learning system for detecting fraudulent financial transactions, generating risk scores, explaining predictions, and monitoring production data drift.**

The platform was built using the **IEEE-CIS Fraud Detection dataset** and follows a production-oriented workflow covering model development, temporal validation, explainability, API serving, containerization, cloud deployment, experiment tracking, automated testing, and drift monitoring.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![LightGBM](https://img.shields.io/badge/Model-LightGBM-green)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B)
![Docker](https://img.shields.io/badge/Container-Docker-2496ED)
![MLflow](https://img.shields.io/badge/Experiment%20Tracking-MLflow-0194E2)
![Railway](https://img.shields.io/badge/Deployment-Railway-7B2CBF)
![Pytest](https://img.shields.io/badge/Testing-Pytest-yellow)

**[🚀 Live Dashboard](https://alert-solace-production-c829.up.railway.app)** &nbsp;•&nbsp;
**[📘 API Docs](https://real-time-fraud-detection-platform-production.up.railway.app/docs)** &nbsp;•&nbsp;
**[💚 Health Check](https://real-time-fraud-detection-platform-production.up.railway.app/health)** &nbsp;•&nbsp;
**[💻 Source Code](https://github.com/Satyamsoni07/real-time-fraud-detection-platform)**

</div>

---

## 📑 Table of Contents

- [Live Demo](#live-demo)
- [What the Platform Does](#what-the-platform-does)
- [System Architecture](#system-architecture)
- [Dataset & Problem Formulation](#dataset--problem-formulation)
- [Temporal Train / Validation / Test Strategy](#temporal-train--validation--test-strategy)
- [Exploratory Data Analysis & Feature Engineering](#exploratory-data-analysis--feature-engineering)
- [Production Preprocessing Pipeline](#production-preprocessing-pipeline)
- [Data Leakage Prevention](#data-leakage-prevention)
- [Model Development & Comparison](#model-development--comparison)
- [Hyperparameter Optimization](#hyperparameter-optimization)
- [Decision Threshold Optimization](#decision-threshold-optimization)
- [Final Untouched Test Performance](#final-untouched-test-performance)
- [Risk Scoring & Decision Intelligence](#risk-scoring--decision-intelligence)
- [Probability Calibration](#probability-calibration)
- [SHAP Explainability](#shap-explainability)
- [MLOps & Production Engineering](#mlops--production-engineering)
- [Automated Testing](#automated-testing)
- [Production Data Drift Monitoring](#production-data-drift-monitoring)
- [Containerization with Docker](#containerization-with-docker)
- [Cloud Deployment](#cloud-deployment)
- [Project Structure](#project-structure)
- [Run Locally with Docker](#run-locally-with-docker)
- [Run Automated Tests](#run-automated-tests)
- [API Usage](#api-usage)
- [SHAP Explanation Endpoint](#shap-explanation-endpoint)
- [Limitations](#limitations)
- [V2 Roadmap](#v2-roadmap)
- [Key Engineering Takeaways](#key-engineering-takeaways)
- [Repository](#repository)
- [Author](#author)

---

## Live Demo

### 🖥️ Fraud Risk Intelligence Dashboard
[Open Live Streamlit Application](https://alert-solace-production-c829.up.railway.app)

### ⚙️ FastAPI Backend
[Open Interactive API Documentation](https://real-time-fraud-detection-platform-production.up.railway.app/docs)

### 💚 API Health Check
[Check API Status](https://real-time-fraud-detection-platform-production.up.railway.app/health)

---

## What the Platform Does

Given a financial transaction, the system:

1. Applies the same preprocessing pipeline used during model development.
2. Generates a fraud-risk estimate using an optimized LightGBM classifier.
3. Converts the model output into an operational risk score.
4. Assigns the transaction to a **Low, Medium, High, or Critical** risk band.
5. Recommends an appropriate review action.
6. Generates local SHAP explanations showing which features pushed the prediction toward fraud or genuine behavior.
7. Supports production data-drift monitoring using Population Stability Index (PSI).

The deployed system is accessible through both a **Streamlit user interface** and a **FastAPI REST API**.

---

## System Architecture

```mermaid
flowchart LR

    U[User / Recruiter] --> S[Streamlit Dashboard]

    S -->|REST API Request| A[FastAPI Service]

    A --> P[Production Preprocessing Pipeline]

    P --> M[Optimized LightGBM Model]

    M --> R[Fraud Risk Intelligence]

    R --> RS[Risk Score]
    R --> RB[Risk Band]
    R --> RA[Recommended Action]

    M --> SHAP[SHAP Explainability]
    SHAP --> S

    RS --> S
    RB --> S
    RA --> S

    subgraph MLOps
        ML[MLflow Experiment Tracking]
        D[PSI Data Drift Monitoring]
        T[Pytest Automated Tests]
    end

    subgraph Deployment
        DC[Docker Containers]
        RW[Railway Cloud]
    end

    M -. tracked by .-> ML
    P -. monitored by .-> D
    A -. tested by .-> T

    A --> DC
    S --> DC
    DC --> RW
```

### 🔄 Inference Flow

A transaction submitted through the dashboard is sent to the FastAPI backend. The backend reconstructs the production feature pipeline, including engineered features, missing-value handling, frequency encoding, and one-hot encoding.

The processed feature vector is passed to the tuned LightGBM classifier, which produces a fraud-risk estimate. A validation-selected decision threshold converts this score into a fraud prediction, while the risk-scoring layer assigns an operational risk band and recommended action.

For explainability, the API can generate transaction-level SHAP explanations showing which features pushed the model output toward fraud or genuine behavior.

### 🧰 MLOps Layer

The production system also includes:

- **MLflow** for tracking the selected model's hyperparameters, validation/test metrics, metadata, decision threshold, and deployable artifact.
- **Pytest** for automated preprocessing, inference, API validation, and SHAP endpoint tests.
- **PSI-based drift monitoring** for comparing later transaction distributions against the chronological training-period reference baseline.
- **Docker and Docker Compose** for reproducible containerized execution.
- **Railway** for publicly accessible cloud deployment of the Streamlit frontend and FastAPI backend.

---

## Dataset & Problem Formulation

This project uses the **IEEE-CIS Fraud Detection dataset**, which contains transaction-level and identity-related information for online payment activity.

### 📊 Dataset Scale

| | |
|---|---:|
| **Transactions** | 590,540 |
| **Merged columns** | 434 (after combining transaction and identity data) |
| **Target variable** | `isFraud` |
| **Fraud rate** | ~3.50% |
| **Genuine transactions** | ~96.50% |

This creates a strongly imbalanced binary-classification problem where overall accuracy is not an appropriate primary metric.

### 🎯 Problem Objective

The goal is not simply to classify transactions as fraud or genuine.

The system is designed to:

- rank transactions by fraud risk,
- identify high-risk transactions for investigation,
- minimize unnecessary false-positive reviews,
- provide interpretable explanations,
- and support production monitoring over time.

---

## Temporal Train / Validation / Test Strategy

Instead of randomly splitting the dataset, transactions were divided chronologically:

| Dataset | Share | Approx. Rows | Purpose |
|---|---:|---:|---|
| Training | 70% | 413,378 | Model fitting |
| Validation | 15% | 88,581 | Hyperparameter and threshold selection |
| Test | 15% | 88,581 | Final untouched evaluation |

### ⏱️ Why Chronological Splitting?

Fraud detection is inherently time-dependent.

In production, a model is trained using historical transactions and then applied to future transactions. A random split can mix earlier and later fraud patterns across training and evaluation sets, producing an overly optimistic estimate of real-world performance.

The chronological split better simulates the production scenario:

```text
Historical Transactions
        ↓
Model Training
        ↓
Future Transactions
        ↓
Fraud Detection
```

The test set remained untouched until model selection and threshold tuning were completed.

This allowed the final evaluation to measure how well the selected model generalized to a later time period.

---

## Exploratory Data Analysis & Feature Engineering

The merged IEEE-CIS dataset contains hundreds of numerical, categorical, anonymized, and heavily missing features. The analysis focused on identifying patterns that were useful for fraud detection without making unsupported assumptions about anonymized variables.

### 🔍 Key EDA Findings

- Fraud represented only about **3.5%** of transactions, confirming a severe class imbalance.
- `TransactionAmt` was strongly right-skewed, with substantial overlap between fraud and genuine transactions.
- Several categorical variables showed different fraud rates across groups, including:
  - `ProductCD`
  - `card4`
  - `card6`
  - `DeviceType`
  - `P_emaildomain`
- Missingness itself carried predictive information.
- Several anonymized `V` and `C` variables showed meaningful association with the fraud target.
- `TransactionDT` behaved as elapsed time rather than a true calendar timestamp, so it was used only to derive relative temporal features.

### 🛠️ Engineered Features

Four additional features were created:

- `TransactionDay`
- `TransactionHour`
- `DeviceInfo_missing`
- `MissingCount`

`TransactionDay` and `TransactionHour` were derived from `TransactionDT`, while the missingness-related features captured whether information was absent and how many fields were missing for each transaction.

---

## Production Preprocessing Pipeline

All preprocessing transformations were fitted using the **training period only** to prevent data leakage.

### Numerical Features

- Missing numerical values were imputed using **training-set medians**.
- Numerical features were retained without standardization for the final LightGBM model.

### Categorical Features

Categorical variables were divided by cardinality:

- **25 low-cardinality features** → One-Hot Encoding
- **6 high-cardinality features** → Frequency Encoding

The high-cardinality features were:

```text
DeviceInfo
id_33
id_31
id_30
R_emaildomain
P_emaildomain
```

Frequency maps were calculated from the training split only. Categories unseen during inference are mapped to a frequency of zero.

Low-cardinality features were encoded using:

```text
OneHotEncoder(handle_unknown="ignore")
```

which allows the production system to handle unseen categories without failing.

### 🧮 Final Model Input

| | |
|---|---:|
| Original raw features | 432 |
| Engineered features | 4 |
| **Processed model features** | **497** |

The resulting feature matrix was stored as a sparse representation to reduce memory usage.

---

## Data Leakage Prevention

Several safeguards were used to avoid leaking future information into model development:

- ✅ chronological train/validation/test splitting
- ✅ numerical medians fitted only on training data
- ✅ frequency maps calculated only on training data
- ✅ one-hot encoder fitted only on training categories
- ✅ validation data used for model and threshold selection
- ✅ final test data kept untouched until the final evaluation

The same saved preprocessing objects are reused during API inference, ensuring that production transactions undergo the exact transformations used during model development.

---

## Model Development & Comparison

Multiple models were evaluated to establish progressively stronger baselines and compare performance on the same chronological validation split.

### 🏆 Models Evaluated

| Model | Validation PR-AUC | Validation ROC-AUC | Validation F1 |
|---|---:|---:|---:|
| Logistic SGD Baseline | 0.3932 | 0.8416 | 0.3467 |
| Decision Tree | 0.3511 | 0.7898 | 0.3485 |
| Random Forest | 0.4514 | 0.8655 | 0.3436 |
| CatBoost | 0.5122 | 0.8794 | 0.4495 |
| XGBoost | 0.5618 | 0.9076 | 0.4955 |
| **LightGBM** | **0.5706** | **0.9135** | **0.5053** |

LightGBM produced the strongest baseline performance and was selected for hyperparameter optimization.

### Why PR-AUC Was the Primary Metric

Because fraud accounts for only about **3.5%** of transactions, ROC-AUC alone can appear strong even when the model performs poorly on the minority class.

PR-AUC focuses more directly on the trade-off between:

- **Precision** — how many flagged transactions are actually fraudulent
- **Recall** — how much fraud the model successfully captures

For this reason, **validation PR-AUC** was used as the main optimization metric.

---

## Hyperparameter Optimization

LightGBM was tuned using **Optuna**.

The selected configuration included:

```text
n_estimators      = 502
learning_rate     ≈ 0.0899
num_leaves        = 59
max_depth         = 8
min_child_samples = 114
colsample_bytree  ≈ 0.793
reg_alpha         ≈ 4.339
reg_lambda        ≈ 0.0062
```

The tuned model achieved:

```text
Validation PR-AUC   ≈ 0.6156
Validation ROC-AUC  ≈ 0.9274
```

This improved substantially over the untuned LightGBM baseline.

A weighted LightGBM/XGBoost soft-voting ensemble was also tested, but the improvement in validation PR-AUC was negligible. The single LightGBM model was therefore retained to avoid unnecessary production complexity.

---

## Decision Threshold Optimization

The default classification threshold of `0.50` was not assumed to be optimal.

Because fraud detection involves asymmetric costs, the decision threshold was tuned using the validation set.

The selected threshold was:

```text
0.243938
```

At this threshold, validation performance was approximately:

| Metric | Validation |
|---|---:|
| Precision | 0.6891 |
| Recall | 0.5079 |
| F1 | 0.5848 |
| PR-AUC | 0.6156 |
| ROC-AUC | 0.9274 |

The threshold was frozen before evaluating the final test period.

---

## Final Untouched Test Performance

The final tuned LightGBM model was evaluated once on the last chronological 15% of transactions.

| Metric | Test Result |
|---|---:|
| **Precision** | **0.5979** |
| **Recall** | **0.4635** |
| **F1 Score** | **0.5222** |
| **ROC-AUC** | **0.9040** |
| **PR-AUC** | **0.5369** |

### Test Confusion Matrix

```text
True Negatives  = 84,537
False Positives =    961
False Negatives =  1,654
True Positives  =  1,429
```

The lower test performance compared with validation reflects the difficulty of generalizing to a later time period and provides a more realistic estimate than a random split would likely produce.

The system therefore uses the test results as the final reported performance rather than retuning the model after seeing the test period.

---

## Risk Scoring & Decision Intelligence

The model output is converted into an operational fraud-risk score:

```text
Fraud Risk Score = Model Probability × 100
```

The validation-selected decision threshold of approximately `24.39` on the 0–100 risk scale is used as the anchor for risk segmentation.

### 🚦 Risk Bands

| Risk Band | Risk Score | Recommended Action |
|---|---:|---|
| 🟢 Low | < 12.20 | Approve / Normal Monitoring |
| 🟡 Medium | 12.20 – 24.39 | Enhanced Monitoring |
| 🟠 High | 24.39 – 48.79 | Manual Review |
| 🔴 Critical | ≥ 48.79 | Immediate Review / Step-up Verification |

The system deliberately avoids automatically blocking every Critical transaction because high-risk predictions can still include legitimate activity.

### Test-Period Risk Concentration

| Risk Band | Transactions | Actual Fraud Rate | Fraud Captured |
|---|---:|---:|---:|
| 🟢 Low | 84,514 | 1.59% | 43.69% |
| 🟡 Medium | 1,677 | 18.31% | 9.96% |
| 🟠 High | 927 | 31.72% | 9.54% |
| 🔴 Critical | 1,463 | 77.58% | 36.81% |

> **The High + Critical bands represented only about 2.70% of test transactions while capturing approximately 46.35% of all fraud cases.**

This makes the system useful for prioritizing limited investigation capacity rather than treating every transaction equally.

---

## Probability Calibration

Model calibration was evaluated using a calibration curve and Brier score.

The validation Brier score was approximately:

```text
0.0196
```

The model showed reasonably aligned predicted risk and observed fraud frequency, with some underconfidence in higher-risk regions.

Because calibration quality was already acceptable for the V1 system, no additional calibration model was introduced.

The deployed score is therefore described as a **fraud-risk estimate**, rather than an absolute guarantee of true fraud probability.

---

## SHAP Explainability

The platform uses **SHAP (SHapley Additive exPlanations)** to provide both global and transaction-level model explanations.

### Global Explainability

Global SHAP analysis identifies which features have the greatest overall influence on model predictions across many transactions.

### Local Explainability

For an individual transaction, the system shows which feature values push the prediction:

```text
Toward Fraud
or
Toward Genuine
```

The FastAPI backend exposes SHAP explanations through:

```text
POST /explain
```

and the Streamlit dashboard renders the strongest feature impacts as both a chart and detailed table.

For a known fraud example used for production verification, the model produced:

```text
Fraud Risk Estimate ≈ 99.97%
Risk Band           = Critical
Prediction          = Fraud
```

Important SHAP drivers included anonymized features such as `C1`, `C4`, `C12`, `C8`, and `C11`.

Because many IEEE-CIS variables are anonymized, the project does not assign unsupported business meanings to those features. SHAP values are interpreted only as model-impact direction and magnitude.

---

## MLOps & Production Engineering

The project includes several production-oriented components beyond model training.

### MLflow Experiment Tracking

MLflow is used to track the selected production model, including:

- LightGBM hyperparameters
- validation metrics
- final test metrics
- decision threshold
- dataset and split metadata
- deployment tags
- saved production model artifact

The production run is stored under:

```text
Fraud Detection Production Model
└── Optimized LightGBM - Production
```

This provides a reproducible record of the model configuration and evaluation results used for deployment.

---

## Automated Testing

The production code is covered by automated tests using **Pytest**.

The test suite verifies:

- preprocessing output dimensions
- saved model inference
- known-fraud regression prediction
- API health endpoint
- `/predict` endpoint
- malformed input handling
- negative transaction amount validation
- `/explain` SHAP endpoint

Latest test result:

```text
✅ 8 passed
```

A known fraud transaction is also used as a regression test to ensure that model behavior remains consistent after production changes.

The same transaction produced an identical fraud-risk estimate across:

```text
Local Python
Docker Container
Railway Cloud Deployment
```

with a fraud-risk estimate of approximately:

```text
99.9705%
```

---

## Production Data Drift Monitoring

The project includes a lightweight data-drift monitoring framework using **Population Stability Index (PSI)**.

The reference distribution is built from the chronological training period and compared against later transaction batches.

Monitored features include:

```text
Numerical
- TransactionAmt
- C1
- C4
- MissingCount

Categorical
- ProductCD
- card4
- card6
- DeviceType
- P_emaildomain
```

Operational PSI interpretation:

| PSI | Monitoring Status |
|---:|---|
| < 0.10 | 🟢 Stable |
| 0.10 – 0.25 | 🟡 Moderate Drift |
| ≥ 0.25 | 🔴 Significant Drift |

Using the final chronological 15% as a pseudo-production period, the monitor detected:

```text
Stable features            = 8
Moderate drift features    = 1
Significant drift features = 0
```

`MissingCount` showed the largest shift:

```text
PSI ≈ 0.228
Status = Moderate Drift
```

This indicates that missing-data patterns changed between the historical training period and later transactions.

The system reports this as an operational monitoring signal rather than assuming that drift directly caused any model-performance change.

---

## Containerization with Docker

The backend and frontend are containerized separately.

### FastAPI Container

Contains:

```text
FastAPI
Production preprocessing
LightGBM
SHAP
Saved model artifact
```

### Streamlit Container

Contains:

```text
Streamlit dashboard
Demo transaction
HTTP client
```

Docker Compose connects both services through an internal network:

```text
Browser
   ↓
Streamlit Container
   ↓
FastAPI Container
   ↓
LightGBM + SHAP
```

The FastAPI container also includes a `/health` endpoint and Docker health check.

The complete local platform can be started with:

```bash
docker compose up -d
```

and stopped with:

```bash
docker compose down
```

---

## Cloud Deployment

Both services are deployed on **Railway** using Docker-based deployments.

### 🌐 Public Services

**Streamlit Dashboard**

https://alert-solace-production-c829.up.railway.app

**FastAPI Documentation**

https://real-time-fraud-detection-platform-production.up.railway.app/docs

The deployed architecture is:

```text
Internet
   ↓
Streamlit Service
   ↓ HTTPS
FastAPI Service
   ↓
Preprocessing
   ↓
LightGBM
   ↓
Risk Intelligence + SHAP
```

The model was verified after deployment using the same known fraud transaction used locally and inside Docker, producing an identical prediction.

---

## Project Structure

```text
real-time-fraud-detection-platform/
│
├── api/
│   └── main.py
│
├── dashboard/
│   └── app.py
│
├── models/
│   └── fraud_detection_artifacts.joblib
│
├── src/
│   ├── __init__.py
│   └── inference.py
│
├── tests/
│   ├── __init__.py
│   ├── test_api.py
│   ├── test_inference.py
│   └── test_preprocessing.py
│
├── monitoring/
│   ├── build_reference_baseline.py
│   ├── create_pseudo_production_batch.py
│   ├── drift_monitor.py
│   ├── reference_baseline.json
│   └── run_drift_check.py
│
├── mlflow_tracking/
│   └── log_final_model.py
│
├── sample_data/
│   └── fraud_example.json
│
├── Dockerfile
├── Dockerfile.dashboard
├── docker-compose.yml
│
├── requirements-api.txt
├── requirements-dashboard.txt
├── requirements.txt
│
├── .dockerignore
├── .gitignore
└── README.md
```

### Main Components

| Path | Description |
|---|---|
| `src/inference.py` | production preprocessing, model inference, risk scoring, and SHAP explanation logic |
| `api/main.py` | FastAPI REST service exposing health, prediction, and explanation endpoints |
| `dashboard/app.py` | Streamlit interface for interactive fraud-risk analysis |
| `models/` | serialized production model and preprocessing artifacts |
| `tests/` | automated regression, preprocessing, inference, and API tests |
| `monitoring/` | PSI-based production data-drift monitoring utilities |
| `mlflow_tracking/` | MLflow experiment logging for the selected production model |
| `sample_data/` | known fraud transaction used for demonstration and regression verification |

---

## Run Locally with Docker

### Prerequisites

- Git
- Docker Desktop
- Docker Compose

Clone the repository:

```bash
git clone https://github.com/Satyamsoni07/real-time-fraud-detection-platform.git
cd real-time-fraud-detection-platform
```

Build and start both services:

```bash
docker compose up -d --build
```

Once the containers are healthy:

### Streamlit Dashboard

```text
http://localhost:8501
```

### FastAPI Documentation

```text
http://localhost:8001/docs
```

### FastAPI Health Check

```text
http://localhost:8001/health
```

Check container status:

```bash
docker compose ps
```

View logs:

```bash
docker compose logs -f
```

Stop the platform:

```bash
docker compose down
```

---

## Run Automated Tests

Using a compatible Python environment with the project dependencies installed:

```bash
python -m pytest -v
```

Current V1 test suite:

```text
✅ 8 passed
```

---

## API Usage

The FastAPI backend exposes three main endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Service health check |
| `POST` | `/predict` | Fraud-risk prediction |
| `POST` | `/explain` | SHAP explanation |

### Prediction Request

Example request:

```json
{
  "transaction": {
    "TransactionDT": 1000000,
    "TransactionAmt": 250,
    "ProductCD": "W",
    "card4": "visa",
    "card6": "debit",
    "DeviceType": "desktop"
  }
}
```

### Prediction Response

Example response structure:

```json
{
  "fraud_probability": 0.0278,
  "risk_score": 2.78,
  "risk_band": "Low",
  "fraud_prediction": 0,
  "recommended_action": "Approve / Normal Monitoring"
}
```

The API accepts additional transaction fields used by the full 432-feature production schema.

Missing fields are aligned to the expected schema before preprocessing, while required core fields such as `TransactionDT` and `TransactionAmt` are validated by FastAPI/Pydantic.

---

## SHAP Explanation Endpoint

The `/explain` endpoint accepts the same transaction payload and returns the strongest transaction-level feature contributions.

Example response structure:

```json
{
  "explanations": [
    {
      "feature": "C1",
      "feature_value": 195.0,
      "shap_value": 2.146,
      "direction": "Toward Fraud"
    }
  ]
}
```

Positive SHAP contributions move the model output toward fraud, while negative contributions move it toward genuine behavior.

Because many IEEE-CIS variables are anonymized, explanations are reported in terms of model influence rather than unsupported business interpretations.

---

## Limitations

This project is designed as a production-oriented portfolio system, but several limitations remain.

### Delayed Ground Truth

Real fraud labels may arrive after investigation, customer disputes, or chargebacks. Therefore, immediate online monitoring cannot directly measure concept drift or true production recall without delayed labels.

### Dataset Anonymization

Many IEEE-CIS features such as `V` and `C` variables are anonymized. Their predictive influence can be measured, but their real-world semantic meaning cannot be reliably inferred.

### Temporal Generalization

Final test performance was lower than validation performance, demonstrating that fraud patterns can evolve across time periods.

### False Negatives

The Low-risk band still contained a meaningful portion of total fraud cases. The system should therefore be treated as a **risk-prioritization tool**, not a perfect fraud detector.

### Calibration

The model showed acceptable validation calibration, but production probability calibration may change as the transaction population evolves.

### Monitoring Scope

The current V1 drift monitor tracks a selected representative subset of features rather than all 432 raw variables.

---

## V2 Roadmap

Potential improvements include:

- [ ] automated scheduled drift monitoring
- [ ] alerting when PSI exceeds operational thresholds
- [ ] prediction-distribution monitoring
- [ ] delayed-label performance monitoring
- [ ] concept-drift detection
- [ ] automated retraining pipelines
- [ ] model registry and model-version promotion
- [ ] CI/CD with GitHub Actions
- [ ] stronger cloud observability
- [ ] Prometheus/Grafana monitoring
- [ ] expanded feature-level drift coverage
- [ ] advanced probability calibration
- [ ] cost-sensitive threshold optimization
- [ ] champion/challenger model evaluation
- [ ] private service-to-service networking
- [ ] authentication and API rate limiting
- [ ] persistent production inference logging
- [ ] production database integration

---

## Key Engineering Takeaways

This project demonstrates an end-to-end machine learning lifecycle rather than only model training:

```text
Raw Data
   ↓
EDA
   ↓
Leakage-Safe Preprocessing
   ↓
Model Comparison
   ↓
Hyperparameter Optimization
   ↓
Threshold Selection
   ↓
Risk Intelligence
   ↓
SHAP Explainability
   ↓
FastAPI Serving
   ↓
Streamlit Interface
   ↓
Automated Testing
   ↓
MLflow Tracking
   ↓
Dockerization
   ↓
Cloud Deployment
   ↓
Production Drift Monitoring
```

The central design objective was to balance **model performance, interpretability, reproducibility, and deployability** in a realistic fraud-detection workflow.

---

## Repository

GitHub:
https://github.com/Satyamsoni07/real-time-fraud-detection-platform

---

## Author

Built as an end-to-end machine learning engineering project focused on fraud detection, explainability, deployment, and MLOps.

<div align="center">

⭐ *If this project is useful or interesting, consider starring the repository.* ⭐

</div>
