import json
from pathlib import Path

import numpy as np
import pandas as pd


# =========================================================
# PATHS
# =========================================================

MONITORING_DIR = Path(__file__).resolve().parent

BASELINE_PATH = (
    MONITORING_DIR
    / "reference_baseline.json"
)


# =========================================================
# FEATURES TO MONITOR
# =========================================================

MONITORED_NUMERIC_FEATURES = [
    "TransactionAmt",
    "C1",
    "C4",
    "MissingCount",
]


MONITORED_CATEGORICAL_FEATURES = [
    "ProductCD",
    "card4",
    "card6",
    "DeviceType",
    "P_emaildomain",
]


# =========================================================
# LOAD REFERENCE BASELINE
# =========================================================

def load_reference_baseline():
    with open(
        BASELINE_PATH,
        "r",
        encoding="utf-8"
    ) as f:
        return json.load(f)


# =========================================================
# PSI
# =========================================================

def calculate_psi(
    reference_proportions,
    current_proportions,
    epsilon=1e-6
):
    """
    Calculate Population Stability Index (PSI).

    Higher PSI indicates a larger distribution shift
    between reference and current data.
    """

    reference = np.array(
        reference_proportions,
        dtype=float
    )

    current = np.array(
        current_proportions,
        dtype=float
    )

    # Prevent division by zero and log(0)
    reference = np.clip(
        reference,
        epsilon,
        None
    )

    current = np.clip(
        current,
        epsilon,
        None
    )

    psi = np.sum(
        (current - reference)
        * np.log(
            current / reference
        )
    )

    return float(psi)


# =========================================================
# DRIFT SEVERITY
# =========================================================

def classify_drift(psi):
    """
    Operational PSI interpretation.

    < 0.10       -> Stable
    0.10 - 0.25  -> Moderate Drift
    >= 0.25      -> Significant Drift
    """

    if psi < 0.10:
        return "Stable"

    if psi < 0.25:
        return "Moderate Drift"

    return "Significant Drift"


# =========================================================
# NUMERIC FEATURE PSI
# =========================================================

def numeric_feature_psi(
    series,
    baseline_info
):
    """
    Measure numeric drift using:

    1. Value-distribution PSI
    2. Missingness PSI
    """

    series = pd.to_numeric(
        series,
        errors="coerce"
    )

    # -----------------------------------------------------
    # CURRENT MISSINGNESS
    # -----------------------------------------------------

    missing_rate = float(
        series.isna().mean()
    )

    clean = series.dropna()


    # -----------------------------------------------------
    # REFERENCE BIN EDGES
    # -----------------------------------------------------

    cut_points = np.array(
        baseline_info[
            "cut_points"
        ],
        dtype=float
    )

    edges = np.concatenate(
        (
            [-np.inf],
            cut_points,
            [np.inf],
        )
    )


    # -----------------------------------------------------
    # CURRENT VALUE DISTRIBUTION
    # -----------------------------------------------------

    counts, _ = np.histogram(
        clean,
        bins=edges
    )

    reference_proportions = (
        baseline_info[
            "bin_proportions"
        ]
    )

    # Numeric value distribution should be based only
    # on observed/non-missing values because missingness
    # is monitored separately below.
    if len(clean) == 0:

        proportions = np.zeros(
            len(
                reference_proportions
            )
        )

    else:

        proportions = (
            counts / len(clean)
        )


    # -----------------------------------------------------
    # DISTRIBUTION PSI
    # -----------------------------------------------------

    distribution_psi = calculate_psi(
        reference_proportions,
        proportions
    )


    # -----------------------------------------------------
    # MISSINGNESS PSI
    # -----------------------------------------------------

    reference_missing = float(
        baseline_info[
            "missing_rate"
        ]
    )

    missing_psi = calculate_psi(
        [
            reference_missing,
            1 - reference_missing,
        ],
        [
            missing_rate,
            1 - missing_rate,
        ],
    )


    # -----------------------------------------------------
    # TOTAL NUMERIC DRIFT
    # -----------------------------------------------------

    total_psi = (
        distribution_psi
        + missing_psi
    )

    return {
        "psi": total_psi,
        "distribution_psi": (
            distribution_psi
        ),
        "missingness_psi": (
            missing_psi
        ),
        "status": classify_drift(
            total_psi
        ),
    }


# =========================================================
# CATEGORICAL FEATURE PSI
# =========================================================

def categorical_feature_psi(
    series,
    baseline_info
):
    """
    Calculate PSI for a categorical feature.

    Categories not present in the reference top
    categories are grouped into __OTHER__.
    """

    series = (
        series
        .astype(object)
        .where(
            series.notna(),
            "__MISSING__"
        )
        .astype(str)
    )


    # -----------------------------------------------------
    # REFERENCE CATEGORIES
    # -----------------------------------------------------

    reference_categories = list(
        baseline_info.keys()
    )

    known_categories = {
        category
        for category
        in reference_categories
        if category != "__OTHER__"
    }


    # -----------------------------------------------------
    # MAP UNSEEN/RARE VALUES TO OTHER
    # -----------------------------------------------------

    mapped = series.apply(
        lambda value:
        value
        if value in known_categories
        else "__OTHER__"
    )


    # -----------------------------------------------------
    # CURRENT DISTRIBUTION
    # -----------------------------------------------------

    current_distribution = (
        mapped.value_counts(
            normalize=True
        )
    )

    reference_proportions = []
    current_proportions = []


    for category in (
        reference_categories
    ):

        reference_proportions.append(
            baseline_info[
                category
            ]
        )

        current_proportions.append(
            float(
                current_distribution.get(
                    category,
                    0.0
                )
            )
        )


    # -----------------------------------------------------
    # PSI
    # -----------------------------------------------------

    psi = calculate_psi(
        reference_proportions,
        current_proportions
    )

    return {
        "psi": psi,
        "status": classify_drift(
            psi
        ),
    }


# =========================================================
# BUILD MISSING COUNT
# =========================================================

def add_missing_count(
    data
):
    """
    Add MissingCount if the incoming dataset
    does not already contain it.
    """

    data = data.copy()

    if "MissingCount" not in (
        data.columns
    ):

        data[
            "MissingCount"
        ] = (
            data
            .isna()
            .sum(axis=1)
        )

    return data


# =========================================================
# COMPLETE DRIFT REPORT
# =========================================================

def generate_drift_report(
    current_data
):
    """
    Compare current data against the saved
    training-period reference baseline.
    """

    baseline = (
        load_reference_baseline()
    )

    current_data = add_missing_count(
        current_data
    )

    results = []


    # -----------------------------------------------------
    # NUMERIC FEATURES
    # -----------------------------------------------------

    for feature in (
        MONITORED_NUMERIC_FEATURES
    ):

        if feature not in (
            current_data.columns
        ):
            continue

        result = numeric_feature_psi(
            current_data[
                feature
            ],
            baseline[
                "numeric_features"
            ][feature]
        )

        results.append({
            "feature": feature,
            "feature_type": (
                "numeric"
            ),
            **result,
        })


    # -----------------------------------------------------
    # CATEGORICAL FEATURES
    # -----------------------------------------------------

    for feature in (
        MONITORED_CATEGORICAL_FEATURES
    ):

        if feature not in (
            current_data.columns
        ):
            continue

        result = (
            categorical_feature_psi(
                current_data[
                    feature
                ],
                baseline[
                    "categorical_features"
                ][feature]
            )
        )

        results.append({
            "feature": feature,
            "feature_type": (
                "categorical"
            ),
            **result,
        })


    # -----------------------------------------------------
    # FINAL REPORT
    # -----------------------------------------------------

    report = pd.DataFrame(
        results
    )

    if not report.empty:

        report = (
            report
            .sort_values(
                "psi",
                ascending=False
            )
            .reset_index(
                drop=True
            )
        )

    return report