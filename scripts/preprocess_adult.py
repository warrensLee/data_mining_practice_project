# scripts/preprocess_adult.py
import argparse
import json
from pathlib import Path
import pandas as pd

# ----- Column names from adult.names -----
COLS = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country",
    "income"
]

NUMERIC_COLS = [
    "age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"
]

CATEGORICAL_COLS = [
    "workclass", "education", "marital-status", "occupation", "relationship",
    "race", "sex", "native-country"
]

TARGET_COL = "income"


def load_raw(data_dir: Path):
    """Load train/test with consistent parsing. Treat '?' as NA. Clean income label in test."""
    train_path = data_dir / "adult.data"
    test_path  = data_dir / "adult.test"

    # Training
    train = pd.read_csv(
        train_path,
        header=None, names=COLS,
        na_values="?",
        skipinitialspace=True
    )

    # Test: ignore the leading comment line(s) that start with '|'
    test = pd.read_csv(
        test_path,
        header=None, names=COLS,
        na_values="?",
        skipinitialspace=True,
        comment="|"
    )

    # Adult test labels have trailing '.' like '>50K.' — remove it and strip spaces
    test[TARGET_COL] = test[TARGET_COL].astype(str).str.strip().str.replace(".", "", regex=False)

    # Also normalize train labels (strip spaces, just in case)
    train[TARGET_COL] = train[TARGET_COL].astype(str).str.strip()

    return train, test


def drop_unknowns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop any rows containing NA (which came from '?')."""
    before = len(df)
    df2 = df.dropna().copy()
    after = len(df2)
    print(f"  Dropped {before - after} rows with unknown ('?') values (kept {after}).")
    return df2


def encode_target(df: pd.DataFrame) -> pd.Series:
    """Map target labels to ints (<=50K -> 0, >50K -> 1)."""
    y = df[TARGET_COL].astype(str).str.strip()
    mapping = {"<=50K": 0, ">50K": 1}
    # If you ever see unexpected labels, show them:
    unknown = sorted(set(y.unique()) - set(mapping.keys()))
    if unknown:
        print("  [WARN] Unexpected labels found:", unknown)
    return y.map(mapping)


def version_a_categorical_only(train_raw: pd.DataFrame, test_raw: pd.DataFrame, out_dir: Path):
    """
    Version A:
      - Remove rows with '?'
      - Drop all numeric columns
      - One-hot encode categorical columns (fit on train, align test)
    """
    print("\n[Version A] Categorical-only (for Decision Tree & Naive Bayes)")
    tr = drop_unknowns(train_raw)
    te = drop_unknowns(test_raw)

    # Keep only categorical + target
    keep_cols = CATEGORICAL_COLS + [TARGET_COL]
    tr = tr[keep_cols].copy()
    te = te[keep_cols].copy()

    # One-hot encode categoricals
    Xtr = pd.get_dummies(tr[CATEGORICAL_COLS], drop_first=False)
    Xte = pd.get_dummies(te[CATEGORICAL_COLS], drop_first=False)

    # Align columns (use train's columns as the master)
    Xte = Xte.reindex(columns=Xtr.columns, fill_value=0)

    print(f"  One-hot dims: train={Xtr.shape}, test={Xte.shape}")

    ytr = encode_target(tr)
    yte = encode_target(te)

    # Attach target for saving convenience
    train_out = Xtr.copy()
    train_out[TARGET_COL] = ytr.values

    test_out = Xte.copy()
    test_out[TARGET_COL] = yte.values

    out_dir.mkdir(parents=True, exist_ok=True)
    train_out.to_csv(out_dir / "adult_clean_categorical_train.csv", index=False)
    test_out.to_csv(out_dir / "adult_clean_categorical_test.csv", index=False)

    print("  Saved:")
    print("   - outputs/adult_clean_categorical_train.csv")
    print("   - outputs/adult_clean_categorical_test.csv")


def version_b_binary_all(train_raw: pd.DataFrame, test_raw: pd.DataFrame, out_dir: Path):
    """
    Version B:
      - Remove rows with '?'
      - One-hot encode categorical columns
      - Binarize numeric columns using TRAIN means: col > mean -> 1 else 0
    """
    print("\n[Version B] Binary-all (for kMeans, kNN, SVM, NN)")
    tr = drop_unknowns(train_raw)
    te = drop_unknowns(test_raw)

    # --- Numeric -> binary using TRAIN means ---
    train_means = tr[NUMERIC_COLS].mean()
    print("  Numeric means (train):")
    for k, v in train_means.to_dict().items():
        print(f"    {k}: {v:.4f}")

    Xtr_num = (tr[NUMERIC_COLS] > train_means).astype(int)
    Xte_num = (te[NUMERIC_COLS] > train_means).astype(int)  # IMPORTANT: compare to TRAIN means

    # --- One-hot categorical (fit on train, align test) ---
    Xtr_cat = pd.get_dummies(tr[CATEGORICAL_COLS], drop_first=False)
    Xte_cat = pd.get_dummies(te[CATEGORICAL_COLS], drop_first=False)
    Xte_cat = Xte_cat.reindex(columns=Xtr_cat.columns, fill_value=0)

    # Concatenate numeric (binary) + categorical (one-hot)
    Xtr = pd.concat([Xtr_num, Xtr_cat], axis=1)
    Xte = pd.concat([Xte_num, Xte_cat], axis=1)

    print(f"  Final dims: train={Xtr.shape}, test={Xte.shape}")

    ytr = encode_target(tr)
    yte = encode_target(te)

    # Attach target for saving convenience
    train_out = Xtr.copy()
    train_out[TARGET_COL] = ytr.values

    test_out = Xte.copy()
    test_out[TARGET_COL] = yte.values

    out_dir.mkdir(parents=True, exist_ok=True)
    train_out.to_csv(out_dir / "adult_clean_binary_train.csv", index=False)
    test_out.to_csv(out_dir / "adult_clean_binary_test.csv", index=False)

    # Save the means you used (handy for the report/screenshots)
    with open(out_dir / "numeric_means_used.json", "w") as f:
        json.dump(train_means.to_dict(), f, indent=2)

    print("  Saved:")
    print("   - outputs/adult_clean_binary_train.csv")
    print("   - outputs/adult_clean_binary_test.csv")
    print("   - outputs/numeric_means_used.json")


def main():
    parser = argparse.ArgumentParser(description="Preprocess UCI Adult dataset (two variants).")
    parser.add_argument("--data_dir", default="../data", help="Folder containing adult.data/adult.test")
    parser.add_argument("--out_dir", default="../outputs", help="Folder to write processed CSVs")
    parser.add_argument("--which", choices=["categorical", "binary", "both"], default="both",
                        help="Which preprocessing to run.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)

    train_raw, test_raw = load_raw(data_dir)

    print(f"Loaded raw: train={train_raw.shape}, test={test_raw.shape}")

    if args.which in ("categorical", "both"):
        version_a_categorical_only(train_raw, test_raw, out_dir)

    if args.which in ("binary", "both"):
        version_b_binary_all(train_raw, test_raw, out_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()
