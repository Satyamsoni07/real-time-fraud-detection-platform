import json

import pandas as pd

from src.inference import predict_fraud


def test_known_fraud_transaction():

    # -----------------------------------
    # ARRANGE
    # Load known real fraud transaction
    # -----------------------------------

    with open(
        "sample_data/fraud_example.json",
        "r"
    ) as file:

        demo_data = json.load(file)


    transaction = demo_data["transaction"]

    actual_class = demo_data["actual_class"]


    # Confirm our stored example is actually fraud
    assert actual_class == 1


    raw_transaction = pd.DataFrame(
        [transaction]
    )


    # -----------------------------------
    # ACT
    # Run production inference
    # -----------------------------------

    result = predict_fraud(
        raw_transaction
    )

    prediction = result.iloc[0]


    # -----------------------------------
    # ASSERT
    # Verify expected fraud behaviour
    # -----------------------------------

    assert prediction["Fraud_Prediction"] == 1

    assert prediction["Risk_Band"] == "Critical"

    assert prediction["Fraud_Probability"] > 0.99

    assert prediction["Risk_Score"] > 99