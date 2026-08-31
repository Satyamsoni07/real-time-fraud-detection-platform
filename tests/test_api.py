import json

from fastapi.testclient import TestClient

from api.main import app


# Create a fake client for our FastAPI application
client = TestClient(app)


def test_health_endpoint():

    # -----------------------------------
    # ACT
    # Send GET request to /health
    # -----------------------------------

    response = client.get("/health")


    # -----------------------------------
    # ASSERT
    # -----------------------------------

    assert response.status_code == 200

    assert response.json()["status"] == "healthy"


def test_predict_known_fraud_transaction():

    # -----------------------------------
    # ARRANGE
    # Load known real fraud transaction
    # -----------------------------------

    with open(
        "sample_data/fraud_example.json",
        "r"
    ) as file:

        demo_data = json.load(file)


    payload = {
        "transaction": demo_data["transaction"]
    }


    # -----------------------------------
    # ACT
    # Send transaction to /predict
    # -----------------------------------

    response = client.post(
        "/predict",
        json=payload
    )


    # -----------------------------------
    # ASSERT
    # -----------------------------------

    assert response.status_code == 200

    result = response.json()

    assert result["fraud_prediction"] == 1

    assert result["risk_band"] == "Critical"

    assert result["fraud_probability"] > 0.99

    assert result["risk_score"] > 99

def test_predict_missing_required_fields():

    payload = {
        "transaction": {
            "ProductCD": "W"
        }
    }

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422


def test_predict_invalid_transaction_amount():

    payload = {
        "transaction": {
            "TransactionDT": 1000000,
            "TransactionAmt": "hello"
        }
    }

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422


def test_predict_negative_transaction_amount():

    payload = {
        "transaction": {
            "TransactionDT": 1000000,
            "TransactionAmt": -500
        }
    }

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422



def test_explain_known_fraud_transaction():

    # -----------------------------------
    # ARRANGE
    # Load known real fraud transaction
    # -----------------------------------

    with open(
        "sample_data/fraud_example.json",
        "r"
    ) as file:

        demo_data = json.load(file)

    payload = {
        "transaction": demo_data["transaction"]
    }


    # -----------------------------------
    # ACT
    # Send transaction to /explain
    # -----------------------------------

    response = client.post(
        "/explain",
        json=payload
    )


    # -----------------------------------
    # ASSERT
    # -----------------------------------

    assert response.status_code == 200

    result = response.json()

    explanations = result["explanations"]

    # We requested top 10 SHAP features
    assert len(explanations) == 10

    # Each item should contain expected fields
    first_item = explanations[0]

    assert "feature" in first_item
    assert "feature_value" in first_item
    assert "shap_value" in first_item
    assert "direction" in first_item

    # Known strongest feature for this fraud example
    assert first_item["feature"] == "C1"

    # It should push toward fraud
    assert first_item["direction"] == "Toward Fraud"