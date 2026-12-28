import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_complex_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
)

REQUIRED_COLUMNS = {"trans_num", "cc_num", "amt", "trans_date_trans_time", "is_fraud"}


def validate_transactions(df: pd.DataFrame) -> None:
    """Check normalized transactions without changing them or logging row values."""
    if len(df) == 0:
        raise ValueError("Transaction dataset is empty")
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))

    errors: list[str] = []
    for column in ("trans_num", "cc_num"):
        ids = df[column].astype("string").str.strip()
        blank = ids.fillna("").eq("")
        if blank.any():
            errors.append(f"{column}: {blank.sum()} missing or blank")
        if column == "trans_num":
            duplicates = ids[~blank].duplicated(keep=False).sum()
            if duplicates:
                errors.append(f"trans_num: {duplicates} rows with duplicate IDs")

    amounts = df["amt"]
    if (
        not is_numeric_dtype(amounts)
        or is_bool_dtype(amounts)
        or is_complex_dtype(amounts)
    ):
        errors.append("amt: expected a real numeric column")
    else:
        invalid = amounts.isna() | ~np.isfinite(amounts) | amounts.lt(0)
        if invalid.any():
            errors.append(f"amt: {invalid.sum()} missing, non-finite or negative")

    timestamps = df["trans_date_trans_time"]
    if not is_datetime64_any_dtype(timestamps):
        errors.append("trans_date_trans_time: expected parsed timestamps")
    elif timestamps.isna().any():
        errors.append(
            f"trans_date_trans_time: {timestamps.isna().sum()} missing or invalid"
        )

    invalid = ~df["is_fraud"].isin([0, 1])
    if invalid.any():
        errors.append(f"is_fraud: {invalid.sum()} missing or non-binary labels")

    if errors:
        raise ValueError("Transaction validation failed: " + "; ".join(errors))
