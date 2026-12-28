from pathlib import Path

import pandas as pd
import pytest

from sentinel_ml.ingestion import load_transactions
from sentinel_ml.validation import validate_transactions


@pytest.fixture
def transactions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trans_num": ["0001", "0002"],
            "cc_num": ["00123", "00123"],
            "zip": ["01234", "01234"],
            "amt": ["0", "2.50"],
            "is_fraud": ["0", "1.0"],
            "trans_date_trans_time": ["2020-01-01 00:00:00", "2020-01-02 00:00:00"],
        },
        dtype="string",
    )


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "transactions.csv"


def test_valid_csv(transactions: pd.DataFrame, path: Path) -> None:
    transactions.to_csv(path, index=False)
    original = path.read_bytes()
    df = load_transactions(path)
    validate_transactions(df)
    assert path.read_bytes() == original
    for field in ("cc_num", "trans_num", "zip"):
        pd.testing.assert_series_equal(df[field], transactions[field])
    assert df["amt"].tolist() == [0, 2.5]
    assert df["is_fraud"].tolist() == [0, 1]
    assert df["trans_date_trans_time"].iloc[0] == pd.Timestamp("2020-01-01")


def test_missing_file(path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_transactions(path)


def test_unreadable(tmp_path: Path) -> None:
    with pytest.raises(IsADirectoryError):
        load_transactions(tmp_path)


def test_missing_columns(transactions: pd.DataFrame, path: Path) -> None:
    transactions.drop(columns=["amt", "cc_num"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Missing required columns: amt, cc_num"):
        validate_transactions(load_transactions(path))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("trans_date_trans_time", "2020-02-31"),
        ("trans_date_trans_time", None),
        ("amt", "-1"),
        ("amt", "inf"),
        ("amt", "private-value"),
        ("amt", None),
        ("is_fraud", "2"),
        ("is_fraud", "0.5"),
        ("is_fraud", "256"),
        ("is_fraud", "257"),
        ("is_fraud", "-1"),
        ("is_fraud", "1.00000000000000001"),
        ("amt", "-1e-500"),
        ("amt", "1e-500"),
        ("trans_date_trans_time", "2020"),
        ("trans_date_trans_time", "2020-01-01T00:00:00Z"),
        ("is_fraud", None),
        ("is_fraud", "invalid"),
        ("cc_num", None),
        ("cc_num", "   "),
        ("trans_num", None),
        ("trans_num", "   "),
        ("trans_num", "0002"),
    ],
)
def test_invalid_rows(
    transactions: pd.DataFrame, path: Path, field: str, value: str | None
) -> None:
    transactions.loc[0, field] = value
    transactions.to_csv(path, index=False)
    df = load_transactions(path)
    assert len(df) == 2
    with pytest.raises(ValueError, match=field) as error:
        validate_transactions(df)
    assert "private-value" not in str(error.value)
    assert "00123" not in str(error.value)


def test_empty(transactions: pd.DataFrame, path: Path) -> None:
    path.touch()
    with pytest.raises(ValueError, match="Empty"):
        load_transactions(path)
    transactions.head(0).to_csv(path, index=False)
    with pytest.raises(ValueError, match="empty"):
        validate_transactions(load_transactions(path))


@pytest.mark.parametrize("index", [[0, 1], [1, 0], ["00", "01"], [0, None]])
def test_index(
    transactions: pd.DataFrame, path: Path, index: list[int | str | None]
) -> None:
    transactions.index = pd.Index(index)
    transactions.to_csv(path)
    df = load_transactions(path)
    assert ("Unnamed: 0" not in df) == (index == [0, 1])


def test_extra_fields(path: Path) -> None:
    path.write_text("amt,is_fraud\nprivate-value,1,0\n")
    with pytest.raises(pd.errors.ParserError, match="more fields") as error:
        load_transactions(path)
    assert "private-value" not in str(error.value)


@pytest.mark.parametrize(
    "csv_text",
    [
        "is_fraud,is_fraud\n0,private-value\n",
        "amt, ,zip\n1,private-value,01234\n",
        "amt,zip\nprivate-value\n",
        'amt,zip\n"private-value"oops,01234\n',
        'amt,zip\n"private-value,01234\n',
    ],
)
def test_malformed_csv(path: Path, csv_text: str) -> None:
    path.write_text(csv_text)
    with pytest.raises(pd.errors.ParserError) as error:
        load_transactions(path)
    assert "private-value" not in str(error.value)


def test_validation_without_ingestion(transactions: pd.DataFrame) -> None:
    df = transactions.astype(
        {"amt": "float64", "trans_date_trans_time": "datetime64[us]"}
    )
    df["is_fraud"] = [0, 1]
    df.loc[1, "trans_num"] = " 0001 "
    original = df.copy(deep=True)
    with pytest.raises(ValueError, match="trans_num: 2 rows with duplicate IDs"):
        validate_transactions(df)
    pd.testing.assert_frame_equal(df, original)


def test_literal_identifiers(transactions: pd.DataFrame, path: Path) -> None:
    transactions["cc_num"] = ["00012345678901234567890", "NA"]
    transactions["trans_num"] = ["NULL", "1e10"]
    transactions.to_csv(path, index=False)
    df = load_transactions(path)
    for field in ("cc_num", "trans_num"):
        assert df[field].tolist() == transactions[field].tolist()
