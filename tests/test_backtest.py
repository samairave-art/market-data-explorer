import numpy as np
import pandas as pd


def calculate_portfolio_returns(returns):
    return returns.mean(axis=1)


def calculate_total_return(returns):
    equity = (1 + returns).cumprod()
    return equity.iloc[-1] - 1


def calculate_annualized_return(returns, trading_days=252):
    total_return = calculate_total_return(returns)

    return (
        (1 + total_return)
        ** (trading_days / len(returns))
        - 1
    )


def calculate_annualized_volatility(
    returns,
    trading_days=252
):
    return returns.std() * np.sqrt(trading_days)


def test_equal_weight_portfolio():
    returns = pd.DataFrame(
        {
            "AAPL": [0.10, 0.20],
            "MSFT": [0.20, 0.00],
        }
    )

    portfolio = calculate_portfolio_returns(returns)

    assert np.isclose(portfolio.iloc[0], 0.15)
    assert np.isclose(portfolio.iloc[1], 0.10)


def test_total_return():
    returns = pd.Series([0.10, 0.10])

    total_return = calculate_total_return(returns)

    assert np.isclose(total_return, 0.21)


def test_annualized_volatility():
    returns = pd.Series([0.01] * 252)

    volatility = calculate_annualized_volatility(
        returns
    )

    assert np.isclose(
        volatility,
        returns.std() * np.sqrt(252)
    )


def test_annualized_return():
    returns = pd.Series([0.01] * 252)

    annualized = calculate_annualized_return(
        returns
    )

    assert np.isclose(
        annualized,
        (1.01 ** 252) - 1
    )