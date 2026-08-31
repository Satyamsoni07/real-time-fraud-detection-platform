import argparse
from pathlib import Path

import pandas as pd


# =========================================================
# FEATURES NEEDED BY OUR DRIFT MONITOR
# =========================================================

TRANSACTION_FEATURES = [
    "TransactionID",
    "TransactionAmt",
    "C1",
    "C4",
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
]


def create_pseudo_production_batch(
    transaction_path,
    identity_path
):
    # -----------------------------------------------------
    # FIND WHERE THE FINAL 15% STARTS
    # -----------------------------------------------------

    print("Reading transaction IDs...")

    transaction_ids = pd.read_csv(
        transaction_path,
        usecols=["TransactionID"]
    )

    total_rows = len(transaction_ids)

    production_start = int(
        total_rows * 0.85
    )

    production_ids = set(
        transaction_ids.iloc[
            production_start:
        ]["TransactionID"]
    )

    expected_rows = (
        total_rows - production_start
    )

    print(
        f"Total rows: {total_rows:,}"
    )

    print(
        f"Pseudo-production rows: "
        f"{expected_rows:,}"
    )

    del transaction_ids


    # -----------------------------------------------------
    # READ IDENTITY DATA
    # -----------------------------------------------------

    identity_parts = []

    print("Reading production-period identity data...")

    for chunk in pd.read_csv(
        identity_path,
        chunksize=50_000
    ):
        chunk = chunk[
            chunk["TransactionID"].isin(
                production_ids
            )
        ].copy()

        if chunk.empty:
            continue

        identity_feature_cols = [
            column
            for column in chunk.columns
            if column != "TransactionID"
        ]

        chunk[
            "IdentityMissingCount"
        ] = (
            chunk[
                identity_feature_cols
            ]
            .isna()
            .sum(axis=1)
        )

        identity_parts.append(
            chunk[
                [
                    "TransactionID",
                    "DeviceType",
                    "IdentityMissingCount",
                ]
            ]
        )

    identity_current = pd.concat(
        identity_parts,
        ignore_index=True
    )

    # Identity table contains 40
    # non-ID features.
    identity_feature_count = 40


    # -----------------------------------------------------
    # READ FINAL 15% OF TRANSACTION DATA
    # -----------------------------------------------------

    current_parts = []

    rows_seen = 0

    print("Reading pseudo-production transactions...")

    for chunk in pd.read_csv(
        transaction_path,
        chunksize=50_000
    ):
        chunk_start = rows_seen
        chunk_end = rows_seen + len(chunk)

        rows_seen = chunk_end

        # Entire chunk is before production period
        if chunk_end <= production_start:
            continue

        # Production period begins inside this chunk
        if chunk_start < production_start:
            offset = (
                production_start
                - chunk_start
            )

            chunk = chunk.iloc[
                offset:
            ].copy()

        # Missingness across transaction features
        transaction_missing = (
            chunk.isna().sum(axis=1)
        )

        working = chunk[
            TRANSACTION_FEATURES
        ].copy()

        working[
            "TransactionMissingCount"
        ] = transaction_missing.to_numpy()

        current_parts.append(
            working
        )

    current_data = pd.concat(
        current_parts,
        ignore_index=True
    )


    # -----------------------------------------------------
    # MERGE DEVICE / IDENTITY MISSINGNESS
    # -----------------------------------------------------

    current_data = current_data.merge(
        identity_current,
        on="TransactionID",
        how="left"
    )

    identity_missing = (
        current_data[
            "IdentityMissingCount"
        ]
        .fillna(
            identity_feature_count
        )
    )

    current_data["MissingCount"] = (
        current_data[
            "TransactionMissingCount"
        ]
        + identity_missing
    )


    # -----------------------------------------------------
    # KEEP ONLY MONITORING FEATURES
    # -----------------------------------------------------

    current_data = current_data[
        [
            "TransactionAmt",
            "C1",
            "C4",
            "MissingCount",
            "ProductCD",
            "card4",
            "card6",
            "DeviceType",
            "P_emaildomain",
        ]
    ]


    # -----------------------------------------------------
    # SAVE
    # -----------------------------------------------------

    output_path = (
        Path(__file__).resolve().parent
        / "pseudo_production_batch.csv"
    )

    current_data.to_csv(
        output_path,
        index=False
    )

    print()
    print(
        "Pseudo-production batch created successfully!"
    )

    print(
        "Shape:",
        current_data.shape
    )

    print(
        "Saved to:",
        output_path
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--transaction",
        required=True
    )

    parser.add_argument(
        "--identity",
        required=True
    )

    args = parser.parse_args()

    create_pseudo_production_batch(
        args.transaction,
        args.identity
    )