import argparse
from pathlib import Path

from sentinel_ml.ingestion import load_transactions
from sentinel_ml.validation import validate_transactions


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and profile a Sparkov CSV.")
    parser.add_argument(
        "path", type=Path, nargs="?", default=Path("data/raw/fraudTrain.csv")
    )
    args = parser.parse_args()
    df = load_transactions(args.path)
    validate_transactions(df)

    print("\nDataset dimensions:")
    print(df.shape)

    print("\nColumn data types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isna().sum())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    print("\nClass distribution:")
    print(df["is_fraud"].value_counts())

    print("\nClass distribution (%):")
    print(df["is_fraud"].value_counts(normalize=True) * 100)


if __name__ == "__main__":
    main()
