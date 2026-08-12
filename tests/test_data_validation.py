import pandas as pd
import pytest

from src.data_validation import validate_prices


def test_valid_prices():
    df = pd.DataFrame(
        {
            "AAPL": [100.0, 101.0, 102.0],
            "MSFT": [200.0, 201.0, 202.0],
        },
        index=pd.to_datetime(
            ["2026-01-01", "2026-01-02", "2026-01-05"]
        ),
    )

    assert validate_prices(df) is True


def test_empty_dataframe():
    df = pd.DataFrame()

    with pytest.raises(ValueError, match="empty"):
        validate_prices(df)


def test_duplicate_dates():
    df = pd.DataFrame(
        {"AAPL": [100.0, 101.0]},
        index=pd.to_datetime(
            ["2026-01-01", "2026-01-01"]
        ),
    )

    with pytest.raises(ValueError, match="Duplicate"):
        validate_prices(df)


def test_unsorted_dates():
    df = pd.DataFrame(
        {"AAPL": [100.0, 101.0]},
        index=pd.to_datetime(
            ["2026-01-02", "2026-01-01"]
        ),
    )

    with pytest.raises(ValueError, match="sorted"):
        validate_prices(df)


def test_non_positive_prices():
    df = pd.DataFrame(
        {"AAPL": [100.0, 0.0, 102.0]},
        index=pd.date_range(
            "2026-01-01",
            periods=3,
        ),
    )

    with pytest.raises(ValueError, match="Non-positive"):
        validate_prices(df)