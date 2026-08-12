import pandas as pd
import yfinance as yf
from pathlib import Path


# ============================================================
# Configuration
# ============================================================

DATA_DIR = Path("data/processed")
FIGURES_DIR = Path("data/figures")

BENCHMARK = "SPY"
TRADING_DAYS = 252


# ============================================================
# Load stock returns
# ============================================================

def load_returns(
    file_path=DATA_DIR / "returns.csv",
):
    """Load stock return data."""

    return pd.read_csv(
        file_path,
        index_col=0,
        parse_dates=True,
    )


# ============================================================
# Download market returns
# ============================================================

def load_market_returns(
    returns,
    benchmark=BENCHMARK,
):
    """Download benchmark prices and calculate returns."""

    market = yf.download(
        benchmark,
        start=returns.index.min(),
        end=returns.index.max()
        + pd.Timedelta(days=1),
        auto_adjust=True,
        progress=False,
    )

    market_prices = market["Close"]

    if isinstance(
        market_prices,
        pd.DataFrame,
    ):
        market_prices = market_prices.iloc[:, 0]

    market_returns = (
        market_prices
        .pct_change()
        .dropna()
    )

    market_returns.name = benchmark

    return market_returns


# ============================================================
# Align stock and market returns
# ============================================================

def align_returns(
    returns,
    market_returns,
):
    """Align stock and benchmark returns by date."""

    return returns.join(
        market_returns,
        how="inner",
    )


# ============================================================
# Factor analysis
# ============================================================

def calculate_factor_statistics(
    returns,
    market_returns,
    trading_days=TRADING_DAYS,
):
    """
    Calculate beta, annualized alpha,
    correlation and R-squared.
    """

    combined = align_returns(
        returns,
        market_returns,
    )

    market_variance = (
        combined[market_returns.name].var()
    )

    if market_variance == 0:
        raise ValueError(
            "Market variance cannot be zero."
        )

    results = []

    benchmark = market_returns.name

    for ticker in returns.columns:

        stock = combined[ticker]
        market = combined[benchmark]

        beta = (
            stock.cov(market)
            / market_variance
        )

        alpha_daily = (
            stock.mean()
            - beta * market.mean()
        )

        alpha_annual = (
            (1 + alpha_daily)
            ** trading_days
            - 1
        )

        correlation = stock.corr(
            market
        )

        r_squared = correlation ** 2

        results.append(
            {
                "ticker": ticker,
                "beta": beta,
                "alpha_annual": alpha_annual,
                "market_correlation": correlation,
                "r_squared": r_squared,
            }
        )

    factor_stats = pd.DataFrame(
        results
    )

    factor_stats = factor_stats.set_index(
        "ticker"
    )

    factor_stats = factor_stats.sort_values(
        "beta",
        ascending=False,
    )

    return factor_stats


# ============================================================
# Save results
# ============================================================

def save_factor_statistics(
    factor_stats,
    output_file=DATA_DIR / "factor_analysis.csv",
):
    """Save factor analysis results."""

    factor_stats.to_csv(
        output_file
    )


# ============================================================
# Main
# ============================================================

def main():

    print()
    print("Starting factor analysis...")
    print()

    returns = load_returns()

    market_returns = load_market_returns(
        returns
    )

    factor_stats = calculate_factor_statistics(
        returns,
        market_returns,
    )

    save_factor_statistics(
        factor_stats
    )

    print()
    print("Factor Analysis")
    print("================")
    print(
        factor_stats.round(4)
    )

    print()
    print("Saved to:")
    print(
        DATA_DIR / "factor_analysis.csv"
    )

    return factor_stats


if __name__ == "__main__":
    main()