import csv
from pathlib import Path
from typing import TextIO

import pandas as pd


def _check_csv(stream: TextIO) -> None:
    """Check structure before pandas can rename headers or pad short rows."""
    rows = csv.reader(stream, strict=True)
    header = next(rows, None)
    if not header:
        raise ValueError("Empty transaction CSV: missing header")
    # Sparkov may include an unnamed leading export index.
    if any(not name.strip() for name in header[1:]) or (
        header[0] and not header[0].strip()
    ):
        raise pd.errors.ParserError("CSV contains a blank column name")
    if len(set(header)) != len(header):
        raise pd.errors.ParserError("CSV contains duplicate column names")
    short = long = 0
    for row in rows:
        if len(row) < len(header):
            short += 1
        elif len(row) > len(header):
            long += 1
    if short or long:
        raise pd.errors.ParserError(
            f"CSV rows with fewer fields: {short}, more fields: {long}"
        )
    stream.seek(0)


def load_transactions(path: Path) -> pd.DataFrame:
    """Read Sparkov CSV data. Validate before use as parse failures become nulls."""
    strings = (
        "cc_num",
        "trans_num",
        "zip",
        "Unnamed: 0",
        "is_fraud",
        "amt",
        "trans_date_trans_time",
    )
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            _check_csv(stream)
            try:
                df = pd.read_csv(
                    stream,
                    dtype=dict.fromkeys(strings, "string"),
                    skip_blank_lines=False,
                    keep_default_na=False,
                    na_values=[""],
                )
            except pd.errors.ParserError:
                raise pd.errors.ParserError("Cannot parse transaction CSV") from None
    except (UnicodeError, csv.Error):
        raise pd.errors.ParserError(
            "Cannot parse transaction CSV as UTF-8 CSV"
        ) from None
    except OSError as exc:
        raise type(exc)(exc.errno, "Cannot read transaction CSV", str(path)) from None

    if not isinstance(df.index, pd.RangeIndex):
        raise pd.errors.ParserError("CSV rows contain more fields than the header")

    if "Unnamed: 0" in df:
        # Compare exact text so zero-padded identifiers are never discarded.
        expected = pd.Series(df.index, dtype="string")
        if df["Unnamed: 0"].equals(expected):
            del df["Unnamed: 0"]

    if "trans_date_trans_time" in df:
        timestamps = df["trans_date_trans_time"]
        # Require a complete local time so pandas cannot fill in missing parts.
        complete = timestamps.str.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}[ T][0-9]{2}:[0-9]{2}:[0-5][0-9](?:\.[0-9]{1,9})?"
        )
        df["trans_date_trans_time"] = pd.to_datetime(
            timestamps.where(complete), format="ISO8601", errors="coerce"
        )
    if "amt" in df:
        raw = df["amt"]
        amounts = pd.to_numeric(raw, errors="coerce").astype("float64")
        # A nonzero significand that underflows must not become a valid zero.
        zeros = amounts.eq(0)
        literal_zero = raw[zeros].str.fullmatch(
            r"\s*[+-]?(?:0+(?:\.0*)?|\.0+)(?:[eE][+-]?[0-9]+)?\s*"
        )
        amounts.loc[literal_zero.index[~literal_zero]] = float("nan")
        df["amt"] = amounts
    if "is_fraud" in df:
        # Only convert exact binary values, avoiding rounding fractional labels.
        labels = df["is_fraud"].str.strip()
        valid = labels.str.fullmatch(r"[01](?:\.0+)?", na=False)
        df["is_fraud"] = labels.where(valid).str[0].astype("Int8")
    return df
