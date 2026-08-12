import numpy as np
import pandas as pd

from src.returns import (
    calculate_simple_returns,
    calculate_log_returns,
    calculate_cumulative_returns,
    calculate_annualized_return,
    calculate_historical_var,
    calculate_expected_shortfall,
    calculate_max_drawdown,
    verify_return_calculation,
)


def test_simple_returns():
    prices = pd.DataFrame(
        {
            "AAPL": [100.0, 110.0, 121.0],
        }
    )

    returns = calculate_simple_returns(prices)

    assert pd.isna(returns.iloc[0, 0])
    assert np.isclose(returns.iloc[1, 0], 0.10)
    assert np.isclose(returns.iloc[2, 0], 0.10)


def test_log_returns():
    prices = pd.DataFrame(
        {
            "AAPL": [100.0, 110.0],
        }
    )

    returns = calculate_log_returns(prices)

    assert pd.isna(returns.iloc[0, 0])
    assert np.isclose(
        returns.iloc[1, 0],
        np.log(1.10),
    )


def test_cumulative_returns():
    returns = pd.Series([0.10, 0.10])

    cumulative = calculate_cumulative_returns(returns)

    assert np.isclose(cumulative.iloc[0], 1.10)
    assert np.isclose(cumulative.iloc[1], 1.21)


def test_annualized_return():
    returns = pd.Series([0.01] * 252)

    annualized = calculate_annualized_return(returns)

    assert np.isclose(
        annualized,
        (1.01 ** 252) - 1,
    )


def test_historical_var():
    returns = pd.DataFrame(
        {
            "AAPL": [-0.10, -0.05, 0.00, 0.05, 0.10],
        }
    )

    var = calculate_historical_var(
        returns,
        confidence_level=0.80,
    )

    assert np.isclose(
        var["AAPL"],
        -0.06,
    )


def test_expected_shortfall():
    returns = pd.DataFrame(
        {
            "AAPL": [-0.10, -0.05, 0.00, 0.05, 0.10],
        }
    )

    es = calculate_expected_shortfall(
        returns,
        confidence_level=0.80,
    )

    assert np.isclose(
        es["AAPL"],
        -0.10,
    )


def test_max_drawdown():
    returns = pd.Series(
        [0.10, -0.20, 0.05]
    )

    drawdown = calculate_max_drawdown(returns)

    assert drawdown < 0
    assert np.isclose(
        drawdown,
        -0.20,
    )


def test_verify_return_calculation():
    prices = pd.DataFrame(
        {
            "AAPL": [100.0, 110.0],
        }
    )

    returns = calculate_simple_returns(prices)

    assert verify_return_calculation(
        prices,
        returns,
    )