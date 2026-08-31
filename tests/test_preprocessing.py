import pandas as pd

from src.inference import (
    preprocess_transactions,
    raw_feature_cols,
    feature_names
)


def test_preprocessing_output_shape():

    # -----------------------------------
    # ARRANGE
    # Create one dummy raw transaction
    # -----------------------------------

    raw_transaction = pd.DataFrame(
        [{}],
        columns=raw_feature_cols
    )


    # -----------------------------------
    # ACT
    # Run production preprocessing
    # -----------------------------------

    processed_transaction = (
        preprocess_transactions(
            raw_transaction
        )
    )


    # -----------------------------------
    # ASSERT
    # Check expected dimensions
    # -----------------------------------

    assert raw_transaction.shape == (
        1,
        432
    )

    assert processed_transaction.shape == (
        1,
        497
    )

    assert processed_transaction.shape[1] == (
        len(feature_names)
    )