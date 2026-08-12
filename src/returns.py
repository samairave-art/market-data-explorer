import numpy as np
import pandas as pd


PRICE_FILE = "data/processed/prices.csv"
RETURN_FILE = "data/processed/returns.csv"
SUMMARY_FILE = "data/processed/return_statistics.csv"
RISK_FILE = "data/processed/risk_statistics.csv"
ROLLING_VAR_FILE = "data/processed/rolling_var.csv"
VALIDATION_FILE = "data/processed/validation_report.csv"

TRADING_DAYS = 252
RISK_FREE_RATE = 0.05


# --------------------------------
# LOAD
# --------------------------------

def load_prices():
    return pd.read_csv(
        PRICE_FILE,
        index_col=0,
        parse_dates=True
    )


# --------------------------------
# RETURNS
# --------------------------------

def calculate_simple_returns(prices):
    return prices.pct_change()


def calculate_log_returns(prices):
    return np.log(prices / prices.shift(1))


def calculate_cumulative_returns(returns):
    return (1 + returns).cumprod()


def calculate_annualized_return(returns):
    returns = returns.dropna()

    if len(returns) == 0:
        return np.nan

    cumulative_growth = (1 + returns).prod()
    years = len(returns) / TRADING_DAYS

    return (cumulative_growth ** (1 / years)) - 1


def calculate_summary_statistics(returns):
    summary = pd.DataFrame(index=returns.columns)

    summary["mean_daily_return"] = returns.mean()
    summary["median_daily_return"] = returns.median()
    summary["daily_volatility"] = returns.std()
    summary["annualized_volatility"] = returns.std() * np.sqrt(TRADING_DAYS)
    summary["annualized_return"] = [
        calculate_annualized_return(returns[ticker])
        for ticker in returns.columns
    ]
    summary["best_daily_return"] = returns.max()
    summary["worst_daily_return"] = returns.min()
    summary["observations"] = returns.count()

    return summary


# --------------------------------
# RISK-ADJUSTED RETURN METRICS
# --------------------------------

def annual_to_daily_rate(annual_rate, trading_days=TRADING_DAYS):
    return ((1 + annual_rate) ** (1 / trading_days)) - 1


def calculate_sharpe_ratio(returns, risk_free_rate=RISK_FREE_RATE):
    daily_rf = annual_to_daily_rate(risk_free_rate)
    excess_returns = returns - daily_rf

    return (excess_returns.mean() / excess_returns.std()) * np.sqrt(TRADING_DAYS)


def calculate_downside_deviation(returns, risk_free_rate=RISK_FREE_RATE):
    daily_rf = annual_to_daily_rate(risk_free_rate)
    downside = (returns - daily_rf).clip(upper=0)

    return np.sqrt((downside ** 2).mean()) * np.sqrt(TRADING_DAYS)


def calculate_sortino_ratio(returns, risk_free_rate=RISK_FREE_RATE):
    daily_rf = annual_to_daily_rate(risk_free_rate)
    excess_return = (returns.mean() - daily_rf) * TRADING_DAYS
    downside_deviation = calculate_downside_deviation(returns, risk_free_rate)

    return excess_return / downside_deviation


def calculate_max_drawdown(returns):
    wealth = (1 + returns).cumprod()
    running_max = wealth.cummax()
    drawdown = (wealth / running_max) - 1

    return drawdown.min()


def calculate_drawdown_series(returns):
    wealth = (1 + returns).cumprod()
    running_max = wealth.cummax()

    return (wealth / running_max) - 1


def calculate_risk_statistics(returns):
    summary = pd.DataFrame(index=returns.columns)

    summary["sharpe_ratio"] = calculate_sharpe_ratio(returns)
    summary["sortino_ratio"] = calculate_sortino_ratio(returns)
    summary["max_drawdown"] = [
        calculate_max_drawdown(returns[ticker])
        for ticker in returns.columns
    ]

    return summary


# --------------------------------
# TAIL RISK: VaR / Expected Shortfall
# --------------------------------

def calculate_historical_var(returns, confidence_level=0.95):
    alpha = 1 - confidence_level
    return returns.quantile(alpha)


def calculate_expected_shortfall(returns, confidence_level=0.95):
    var = calculate_historical_var(returns, confidence_level)
    expected_shortfall = {}

    for ticker in returns.columns:
        asset_returns = returns[ticker].dropna()
        asset_var = var[ticker]
        tail_returns = asset_returns[asset_returns <= asset_var]
        expected_shortfall[ticker] = tail_returns.mean()

    return pd.Series(expected_shortfall)


def calculate_rolling_var(returns, window=252, confidence_level=0.95):
    alpha = 1 - confidence_level

    return returns.rolling(
        window=window,
        min_periods=126
    ).quantile(alpha)


# --------------------------------
# VALIDATION
# --------------------------------

def validate_prices(prices):
    """Validate processed price data."""
    checks = {}

    checks["has_missing_values"] = prices.isna().any().any()
    checks["has_duplicate_dates"] = prices.index.duplicated().any()
    checks["dates_sorted"] = prices.index.is_monotonic_increasing
    checks["has_non_positive_prices"] = (prices <= 0).any().any()

    return checks


def validate_returns(returns):
    """Validate return data."""
    cleaned = returns.dropna(how="all")
    checks = {}

    checks["has_infinite_values"] = np.isinf(cleaned).any().any()
    checks["minimum_observations"] = cleaned.count().min()
    checks["maximum_observations"] = cleaned.count().max()

    return checks


def verify_return_calculation(prices, returns):
    """Independently verify the first simple return."""
    ticker = prices.columns[0]

    first_price = prices[ticker].iloc[0]
    second_price = prices[ticker].iloc[1]

    expected_return = (second_price / first_price) - 1
    calculated_return = returns[ticker].iloc[1]

    return np.isclose(expected_return, calculated_return)


def create_validation_report(
    prices,
    returns,
    var_95,
    var_99,
    es_95,
    es_99,
    risk_stats
):
    """Create validation report for the risk engine."""
    report = {}

    # Price checks
    report["prices_have_no_missing_values"] = not prices.isna().any().any()
    report["prices_have_no_duplicates"] = not prices.index.duplicated().any()
    report["dates_are_sorted"] = prices.index.is_monotonic_increasing
    report["prices_positive"] = (prices > 0).all().all()

    # Return checks
    cleaned_returns = returns.dropna(how="all")
    report["returns_have_no_infinite_values"] = not np.isinf(cleaned_returns).any().any()
    report["return_calculation_correct"] = verify_return_calculation(prices, returns)

    # Tail-risk checks
    report["es95_below_var95"] = (es_95 <= var_95).all()
    report["es99_below_var99"] = (es_99 <= var_99).all()
    report["var99_below_var95"] = (var_99 <= var_95).all()

    # Drawdown check
    report["drawdowns_non_positive"] = (risk_stats["max_drawdown"] <= 0).all()

    return pd.Series(report)


# --------------------------------
# MAIN
# --------------------------------

if __name__ == "__main__":

    prices = load_prices()

    simple_returns = calculate_simple_returns(prices)
    log_returns = calculate_log_returns(prices)
    cumulative_returns = calculate_cumulative_returns(simple_returns)

    # Return statistics
    return_stats = calculate_summary_statistics(simple_returns)

    # Risk statistics
    risk_stats = calculate_risk_statistics(simple_returns)

    # Combine return + risk statistics
    full_stats = return_stats.join(risk_stats)

    # Historical VaR
    var_95 = calculate_historical_var(simple_returns, 0.95)
    var_99 = calculate_historical_var(simple_returns, 0.99)

    # Expected Shortfall
    es_95 = calculate_expected_shortfall(simple_returns, 0.95)
    es_99 = calculate_expected_shortfall(simple_returns, 0.99)

    # Add tail-risk metrics
    full_stats["VaR_95"] = var_95
    full_stats["VaR_99"] = var_99
    full_stats["ES_95"] = es_95
    full_stats["ES_99"] = es_99

    # Rolling VaR
    rolling_var_95 = calculate_rolling_var(
        simple_returns,
        window=252,
        confidence_level=0.95
    )

    # Validation
    validation = create_validation_report(
        prices,
        simple_returns,
        var_95,
        var_99,
        es_95,
        es_99,
        full_stats
    )

    # Save files
    simple_returns.to_csv(RETURN_FILE)
    return_stats.to_csv(SUMMARY_FILE)
    full_stats.to_csv(RISK_FILE)
    rolling_var_95.to_csv(ROLLING_VAR_FILE)
    validation.to_csv(VALIDATION_FILE, header=["result"])

    # Print results
    print("\nRisk Statistics:")
    print(full_stats.round(4))

    print("\nValidation Report:")
    print(validation)

    print(f"\nSaved returns to: {RETURN_FILE}")
    print(f"Saved return statistics to: {SUMMARY_FILE}")
    print(f"Saved risk statistics to: {RISK_FILE}")
    print(f"Saved rolling VaR to: {ROLLING_VAR_FILE}")
    print(f"Saved validation report to: {VALIDATION_FILE}")