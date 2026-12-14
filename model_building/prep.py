"""
Step 2 - Data Preparation
Loads the dataset from the repository data/ folder, cleans it, removes
unnecessary columns, and writes stratified train/test splits to data/processed/.
In GitHub Actions these files are uploaded as a workflow artifact.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/tourism.csv")
OUT_DIR = Path("data/processed")
TARGET = "ProdTaken"
DROP_COLUMNS = ["Unnamed: 0", "CustomerID"]  # row index + identifier: no predictive value
RANDOM_STATE = 42


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Remove unnecessary columns (only those that exist)
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
    print(f"[INFO] Dropped columns: {[c for c in DROP_COLUMNS]}")

    # Fix inconsistent category labels
    df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})

    # Strip whitespace in text columns
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip()

    # Remove exact duplicate rows
    before = len(df)
    df = df.drop_duplicates()
    print(f"[INFO] Removed {before - len(df)} duplicate rows")

    # Drop rows without a target; impute remaining gaps for robustness
    df = df.dropna(subset=[TARGET])
    num_cols = df.select_dtypes(include="number").columns.drop(TARGET)
    cat_cols = df.columns.difference(list(num_cols) + [TARGET])
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    df[TARGET] = df[TARGET].astype(int)
    return df


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    print(f"[INFO] Raw data: {df.shape}")
    df = clean(df)
    print(f"[INFO] Clean data: {df.shape}")
    print(f"[INFO] Gender values after cleaning: {sorted(df['Gender'].unique())}")

    train, test = train_test_split(
        df, test_size=0.2, stratify=df[TARGET], random_state=RANDOM_STATE
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT_DIR / "train.csv", index=False)
    test.to_csv(OUT_DIR / "test.csv", index=False)
    print(f"[INFO] Train: {train.shape}, positive rate {train[TARGET].mean():.2%}")
    print(f"[INFO] Test : {test.shape}, positive rate {test[TARGET].mean():.2%}")
    print(f"[INFO] Saved splits to {OUT_DIR}/")


if __name__ == "__main__":
    main()
