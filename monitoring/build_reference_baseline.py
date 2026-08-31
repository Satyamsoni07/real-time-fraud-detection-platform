import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


NUMERIC_FEATURES = [
    "TransactionAmt",
    "C1",
    "C4",
    "MissingCount",
]

CATEGORICAL_FEATURES = [
    "ProductCD",
    "card4",
    "card6",
    "DeviceType",
    "P_emaildomain",
]


def numeric_baseline(series, n_bins=10):
    series = pd.to_numeric(series, errors="coerce")

    missing_rate = float(series.isna().mean())
    clean = series.dropna()

    # Reference quantile boundaries
    quantiles = np.linspace(0.1, 0.9, n_bins - 1)
    cut_points = np.unique(
        clean.quantile(quantiles).values
    )

    edges = np.concatenate(
        ([-np.inf], cut_points, [np.inf])
    )

    counts, _ = np.histogram(
        clean,
        bins=edges
    )

    proportions = counts / len(clean)

    return {
        "cut_points": [
            float(x) for x in cut_points
        ],
        "bin_proportions": [
            float(x) for x in proportions
        ],
        "missing_rate": missing_rate,
    }


def categorical_baseline(series, top_n=20):
    series = (
        series
        .astype(object)
        .where(series.notna(), "__MISSING__")
        .astype(str)
    )

    proportions = series.value_counts(
        normalize=True
    )

    top = proportions.head(top_n)

    result = {
        str(category): float(value)
        for category, value in top.items()
    }

    other = 1.0 - sum(result.values())

    if other > 0:
        result["__OTHER__"] = float(other)

    return result


def build_reference(transaction_path, identity_path):
    print("Reading transaction IDs...")

    transaction_ids = pd.read_csv(
        transaction_path,
        usecols=["TransactionID"]
    )

    # Same chronological 70% training period
    n_reference = int(
        len(transaction_ids) * 0.70
    )

    reference_ids = set(
        transaction_ids.iloc[
            :n_reference
        ]["TransactionID"]
    )

    del transaction_ids

    print(
        f"Reference rows: {n_reference:,}"
    )

    # -----------------------------------------------------
    # PREPARE IDENTITY INFORMATION
    # -----------------------------------------------------

    identity_parts = []

    print("Reading identity data...")

    for chunk in pd.read_csv(
        identity_path,
        chunksize=50_000
    ):
        chunk = chunk[
            chunk["TransactionID"].isin(
                reference_ids
            )
        ].copy()

        if chunk.empty:
            continue

        identity_feature_cols = [
            c for c in chunk.columns
            if c != "TransactionID"
        ]

        chunk["IdentityMissingCount"] = (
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

    identity_reference = pd.concat(
        identity_parts,
        ignore_index=True
    )

    # IEEE-CIS identity table contributes 40
    # non-ID features after the merge.
    identity_feature_count = 40

    # -----------------------------------------------------
    # READ TRAINING-PERIOD TRANSACTIONS IN CHUNKS
    # -----------------------------------------------------

    numeric_storage = {
        feature: []
        for feature in NUMERIC_FEATURES
    }

    categorical_storage = {
        feature: []
        for feature in CATEGORICAL_FEATURES
    }

    rows_processed = 0

    print("Building reference distributions...")

    for chunk in pd.read_csv(
        transaction_path,
        chunksize=50_000
    ):
        remaining = (
            n_reference - rows_processed
        )

        if remaining <= 0:
            break

        if len(chunk) > remaining:
            chunk = chunk.iloc[:remaining].copy()

        transaction_missing = (
            chunk.isna().sum(axis=1)
        )

        working = chunk[
            [
                "TransactionID",
                "TransactionAmt",
                "C1",
                "C4",
                "ProductCD",
                "card4",
                "card6",
                "P_emaildomain",
            ]
        ].copy()

        working = working.merge(
            identity_reference,
            on="TransactionID",
            how="left"
        )

        identity_missing = (
            working["IdentityMissingCount"]
            .fillna(identity_feature_count)
        )

        working["MissingCount"] = (
            transaction_missing.to_numpy()
            + identity_missing.to_numpy()
        )

        for feature in NUMERIC_FEATURES:
            numeric_storage[feature].append(
                working[feature].copy()
            )

        for feature in CATEGORICAL_FEATURES:
            categorical_storage[feature].append(
                working[feature].copy()
            )

        rows_processed += len(chunk)

        print(
            f"Processed {rows_processed:,} "
            f"/ {n_reference:,}"
        )

    # -----------------------------------------------------
    # CREATE COMPACT BASELINE
    # -----------------------------------------------------

    baseline = {
        "metadata": {
            "dataset": "IEEE-CIS Fraud Detection",
            "reference_split": (
                "First 70% chronological training period"
            ),
            "reference_rows": n_reference,
        },
        "numeric_features": {},
        "categorical_features": {},
    }

    for feature in NUMERIC_FEATURES:
        series = pd.concat(
            numeric_storage[feature],
            ignore_index=True
        )

        baseline["numeric_features"][
            feature
        ] = numeric_baseline(series)

    for feature in CATEGORICAL_FEATURES:
        series = pd.concat(
            categorical_storage[feature],
            ignore_index=True
        )

        baseline["categorical_features"][
            feature
        ] = categorical_baseline(series)

    output_path = (
        Path(__file__).resolve().parent
        / "reference_baseline.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            baseline,
            f,
            indent=2
        )

    print()
    print("Reference baseline created successfully!")
    print("Saved to:", output_path)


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

    build_reference(
        args.transaction,
        args.identity
    )