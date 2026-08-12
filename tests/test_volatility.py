import numpy as np
import pandas as pd

from src.volatility import (
    calculate_ewma_volatility,
    calculate_garch_volatility,
)


def test_ewma_volatility():

    returns = pd.DataFrame(
        {
            "AAPL": [0.01, 0.02, -0.01, 0.00, 0.03],
        }
    )

    volatility = calculate_ewma_volatility(
        returns,
        lambda_=0.94,
    )

    assert volatility.shape == returns.shape

    assert list(volatility.columns) == ["AAPL"]

    assert volatility.index.equals(
        returns.index
    )

    assert volatility["AAPL"].notna().all()

    assert (volatility["AAPL"] >= 0).all()


def test_ewma_invalid_lambda():

    returns = pd.DataFrame(
        {
            "AAPL": [0.01, 0.02, -0.01],
        }
    )

    try:
        calculate_ewma_volatility(
            returns,
            lambda_=1.5,
        )

        assert False

    except ValueError:
        assert True


def test_garch_volatility():

    np.random.seed(42)

    returns = pd.DataFrame(
        {
            "AAPL": np.random.normal(
                0,
                0.01,
                150,
            ),
        }
    )

    volatility = calculate_garch_volatility(
        returns,
    )

    assert volatility.shape == returns.shape

    assert list(volatility.columns) == ["AAPL"]

    assert volatility.index.equals(
        returns.index
    )

    valid_volatility = (
        volatility["AAPL"].dropna()
    )

    assert len(valid_volatility) > 0

    assert (
        valid_volatility >= 0
    ).all()