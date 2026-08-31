from pathlib import Path

import pandas as pd

from monitoring.drift_monitor import generate_drift_report


# =========================================================
# PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CURRENT_DATA_PATH = (
    PROJECT_ROOT
    / "monitoring"
    / "pseudo_production_batch.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "monitoring"
    / "drift_report.csv"
)


# =========================================================
# LOAD PSEUDO-PRODUCTION DATA
# =========================================================

print("Loading pseudo-production batch...")

current_data = pd.read_csv(
    CURRENT_DATA_PATH
)

print(
    "Current batch shape:",
    current_data.shape
)


# =========================================================
# GENERATE DRIFT REPORT
# =========================================================

print()
print("Calculating drift...")

report = generate_drift_report(
    current_data
)


# =========================================================
# DISPLAY RESULTS
# =========================================================

print()
print("=" * 75)
print("DRIFT MONITORING REPORT")
print("=" * 75)

display_columns = [
    "feature",
    "feature_type",
    "psi",
    "status",
]

print(
    report[
        display_columns
    ].to_string(
        index=False
    )
)


# =========================================================
# OVERALL STATUS
# =========================================================

significant_count = (
    report["status"]
    .eq("Significant Drift")
    .sum()
)

moderate_count = (
    report["status"]
    .eq("Moderate Drift")
    .sum()
)

stable_count = (
    report["status"]
    .eq("Stable")
    .sum()
)


print()
print("=" * 75)
print("SUMMARY")
print("=" * 75)

print(
    f"Stable features: {stable_count}"
)

print(
    f"Moderate drift features: "
    f"{moderate_count}"
)

print(
    f"Significant drift features: "
    f"{significant_count}"
)


if significant_count > 0:

    overall_status = (
        "ATTENTION REQUIRED"
    )

elif moderate_count > 0:

    overall_status = (
        "MONITOR CLOSELY"
    )

else:

    overall_status = (
        "STABLE"
    )


print(
    f"Overall monitoring status: "
    f"{overall_status}"
)


# =========================================================
# SAVE REPORT
# =========================================================

report.to_csv(
    OUTPUT_PATH,
    index=False
)

print()
print(
    "Drift report saved to:",
    OUTPUT_PATH
)