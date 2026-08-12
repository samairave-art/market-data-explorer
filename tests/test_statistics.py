import numpy as np
import pandas as pd

from src.statistics import (
    calculate_distribution_statistics,
    normality_test,
    calculate_gaussian_var,
    calculate_squared_returns,
    calculate_rolling_volatility,
)


def test_distribution_statistics():

    returns = pd.DataFrame(
        {
            "AAPL": [
                -0.02,
                -0.01,
                0.00,
                0.01,
                0.02,
            ],
        }
    )

    stats = calculate_distribution_statistics(
        returns
    )

    assert "mean" in stats.columns
    assert "median" in stats.columns
    assert "variance" in stats.columns
    assert "std_dev" in stats.columns
    assert "skewness" in stats.columns
    assert "excess_kurtosis" in stats.columns

    assert np.isclose(
        stats.loc["AAPL", "mean"],
        0.0,
    )

    assert np.isclose(
        stats.loc["AAPL", "median"],
        0.0,
    )


def test_normality_test():

    np.random.seed(42)

    returns = pd.DataFrame(
        {
            "AAPL": np.random.normal(
                0,
                0.01,
                100,
            ),
        }
    )

    results = normality_test(
        returns
    )

    assert "jb_statistic" in results.columns
    assert "p_value" in results.columns

    assert "AAPL" in results.index

    assert results.loc[
        "AAPL",
        "jb_statistic",
    ] >= 0

    assert 0 <= results.loc[
        "AAPL",
        "p_value",
    ] <= 1


def test_gaussian_var():

    returns = pd.DataFrame(
        {
            "AAPL": [
                -0.10,
                -0.05,
                0.00,
                0.05,
                0.10,
            ],
        }
    )

    var_95 = calculate_gaussian_var(
        returns,
        confidence=0.95,
    )

    var_99 = calculate_gaussian_var(
        returns,
        confidence=0.99,
    )

    assert "AAPL" in var_95.index
    assert "AAPL" in var_99.index

    assert var_99["AAPL"] < var_95["AAPL"]


def test_squared_returns():

    returns = pd.DataFrame(
        {
            "AAPL": [
                -0.10,
                0.05,
                -0.02,
            ],
        }
    )

    squared = calculate_squared_returns(
        returns
    )

    assert np.isclose(
        squared.loc[0, "AAPL"],
        0.01,
    )

    assert np.isclose(
        squared.loc[1, "AAPL"],
        0.0025,
    )

    assert (
        squared["AAPL"] >= 0
    ).all()


def test_rolling_volatility():

    returns = pd.DataFrame(
        {
            "AAPL": [0.01] * 30,
        }
    )

    volatility = calculate_rolling_volatility(
        returns,
        window=5,
    )

    assert volatility.shape == returns.shape

    assert (
        volatility["AAPL"].iloc[:4].isna().all()
    )

    assert (
        volatility["AAPL"].iloc[5:].notna().all()
    )

    assert (
        volatility["AAPL"].iloc[5:] >= 0
    ).all()