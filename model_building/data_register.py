"""
Step 1 - Data Registration
Validates the raw dataset in data/ against the expected schema and prints a
summary. Exits with a non-zero code if validation fails so the CI job stops.
"""
import json
import sys
from pathlib import Path

import pandas as pd

DATA_PATH = Path("data/tourism.csv")
REGISTRY_PATH = Path("data/data_registry.json")

EXPECTED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier",
    "DurationOfPitch", "Occupation", "Gender", "NumberOfPersonVisiting",
    "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar",
    "MaritalStatus", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
]
TARGET = "ProdTaken"


def main() -> None:
    if not DATA_PATH.exists():
        sys.exit(f"[FAIL] Dataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    print(f"[INFO] Loaded {DATA_PATH} -> {df.shape[0]} rows x {df.shape[1]} columns")

    # 1. Schema check: every expected column must be present
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if missing:
        sys.exit(f"[FAIL] Missing expected columns: {missing}")
    print(f"[PASS] All {len(EXPECTED_COLUMNS)} expected columns present")
    if extra:
        print(f"[WARN] Extra columns (will be dropped in data prep): {extra}")

    # 2. Target check: binary 0/1
    target_values = set(df[TARGET].dropna().unique())
    if not target_values.issubset({0, 1}):
        sys.exit(f"[FAIL] Target '{TARGET}' has non-binary values: {target_values}")
    print(f"[PASS] Target '{TARGET}' is binary")

    # 3. Uniqueness check on the ID column
    dup_ids = int(df["CustomerID"].duplicated().sum())
    print(f"[{'PASS' if dup_ids == 0 else 'WARN'}] Duplicate CustomerIDs: {dup_ids}")

    # Summary
    print("\n===== DATASET SUMMARY =====")
    print(f"Rows: {len(df)} | Columns: {df.shape[1]}")
    print(f"Missing values (total): {int(df.isna().sum().sum())}")
    print(f"Target distribution:\n{df[TARGET].value_counts().to_string()}")
    print(f"Positive class rate: {df[TARGET].mean():.2%}")
    print("\nColumn types:")
    print(df.dtypes.astype(str).value_counts().to_string())

    # Register: write a small metadata record next to the data
    registry = {
        "dataset": str(DATA_PATH),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "target": TARGET,
        "positive_rate": round(float(df[TARGET].mean()), 4),
        "missing_values": int(df.isna().sum().sum()),
    }
    REGISTRY_PATH.write_text(json.dumps(registry, indent=2))
    print(f"\n[INFO] Dataset registered -> {REGISTRY_PATH}")


if __name__ == "__main__":
    main()
