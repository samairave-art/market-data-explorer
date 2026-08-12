import pandas as pd
import numpy as np
from scipy.stats import norm, jarque_bera


# ============================================================
# 1. Load returns
# ============================================================

RETURNS_FILE = "data/processed/returns.csv"

returns = pd.read_csv(
    RETURNS_FILE,
    index_col=0,
    parse_dates=True
)


# ============================================================
# 2. Distribution statistics
# ============================================================

def calculate_distribution_statistics(returns):

    statistics = pd.DataFrame(
        index=returns.columns
    )

    statistics["mean"] = returns.mean()

    statistics["median"] = returns.median()

    statistics["variance"] = returns.var()

    statistics["std_dev"] = returns.std()

    statistics["skewness"] = returns.skew()

    statistics["excess_kurtosis"] = returns.kurt()

    return statistics


distribution_stats = (
    calculate_distribution_statistics(returns)
)


# ============================================================
# 3. Print distribution statistics
# ============================================================

print("\nDistribution Statistics")
print("=======================")
print(distribution_stats)


# ============================================================
# 4. Save distribution statistics
# ============================================================

distribution_stats.to_csv(
    "data/processed/distribution_statistics.csv"
)


# ============================================================
# 5. Quantile analysis
# ============================================================

quantiles = returns.quantile(
    [
        0.01,
        0.05,
        0.10,
        0.50,
        0.90,
        0.95,
        0.99
    ]
)


print("\nReturn Quantiles")
print("================")
print(quantiles)


quantiles.to_csv(
    "data/processed/return_quantiles.csv"
)


# ============================================================
# 6. Jarque-Bera normality test
# ============================================================

def normality_test(returns):

    results = []

    for ticker in returns.columns:

        series = (
            returns[ticker]
            .dropna()
        )

        statistic, p_value = (
            jarque_bera(series)
        )

        results.append(
            {
                "ticker": ticker,
                "jb_statistic": statistic,
                "p_value": p_value
            }
        )

    return pd.DataFrame(
        results
    ).set_index("ticker")


normality_results = (
    normality_test(returns)
)


# ============================================================
# 7. Print normality results
# ============================================================

print("\nJarque-Bera Normality Test")
print("==========================")
print(normality_results)


# ============================================================
# 8. Save normality results
# ============================================================

normality_results.to_csv(
    "data/processed/normality_tests.csv"
)


# ============================================================
# 9. Gaussian VaR
# ============================================================

def calculate_gaussian_var(
    returns,
    confidence=0.95
):

    z = norm.ppf(
        1 - confidence
    )

    mean = returns.mean()

    std = returns.std()

    return mean + z * std


gaussian_var_95 = (
    calculate_gaussian_var(
        returns,
        0.95
    )
)

gaussian_var_99 = (
    calculate_gaussian_var(
        returns,
        0.99
    )
)


# ============================================================
# 10. Save Gaussian VaR
# ============================================================

gaussian_var = pd.DataFrame(
    {
        "gaussian_var_95": gaussian_var_95,
        "gaussian_var_99": gaussian_var_99
    }
)


print("\nGaussian VaR")
print("============")
print(gaussian_var)


gaussian_var.to_csv(
    "data/processed/gaussian_var.csv"
)


print("\nStep 4A statistical analysis completed successfully!")
# ============================================================
# STEP 4B - Volatility Analysis
# ============================================================

def calculate_squared_returns(returns):
    return returns ** 2


def calculate_rolling_volatility(
    returns,
    window=21
):
    return (
        returns
        .rolling(window)
        .std()
        * np.sqrt(252)
    )


squared_returns = calculate_squared_returns(
    returns
)

rolling_volatility_21 = calculate_rolling_volatility(
    returns,
    window=21
)

rolling_volatility_63 = calculate_rolling_volatility(
    returns,
    window=63
)

rolling_volatility_126 = calculate_rolling_volatility(
    returns,
    window=126
)
import matplotlib.pyplot as plt


ticker = "AAPL"

fig, ax = plt.subplots(
    figsize=(12, 6)
)

ax.plot(
    rolling_volatility_21.index,
    rolling_volatility_21[ticker],
    label="21-Day"
)

ax.plot(
    rolling_volatility_63.index,
    rolling_volatility_63[ticker],
    label="63-Day"
)

ax.plot(
    rolling_volatility_126.index,
    rolling_volatility_126[ticker],
    label="126-Day"
)

ax.set_title(
    "AAPL Rolling Volatility"
)

ax.set_xlabel(
    "Date"
)

ax.set_ylabel(
    "Annualized Volatility"
)

ax.legend()

ax.grid(
    True,
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    "data/figures/AAPL_rolling_volatility.png",
    dpi=150
)

plt.show()
# ============================================================
# STEP 4B - VOLATILITY ANALYSIS
# ============================================================

def calculate_squared_returns(returns):
    return returns ** 2


def calculate_rolling_volatility(
    returns,
    window=21
):
    return (
        returns
        .rolling(window)
        .std()
        * np.sqrt(252)
    )


# Squared returns
squared_returns = calculate_squared_returns(
    returns
)


# Rolling volatility
rolling_volatility_21 = calculate_rolling_volatility(
    returns,
    window=21
)

rolling_volatility_63 = calculate_rolling_volatility(
    returns,
    window=63
)

rolling_volatility_126 = calculate_rolling_volatility(
    returns,
    window=126
)


# Save rolling volatility
rolling_volatility_21.to_csv(
    "data/processed/rolling_volatility_21.csv"
)

rolling_volatility_63.to_csv(
    "data/processed/rolling_volatility_63.csv"
)

rolling_volatility_126.to_csv(
    "data/processed/rolling_volatility_126.csv"
)


print("\nStep 4B rolling volatility completed!")
# ============================================================
# STEP 4B - ROLLING VOLATILITY
# ============================================================

def calculate_squared_returns(returns):
    return returns ** 2


def calculate_rolling_volatility(returns, window=21):
    return (
        returns
        .rolling(window)
        .std()
        * np.sqrt(252)
    )


squared_returns = calculate_squared_returns(returns)

rolling_volatility_21 = calculate_rolling_volatility(
    returns,
    21
)

rolling_volatility_63 = calculate_rolling_volatility(
    returns,
    63
)

rolling_volatility_126 = calculate_rolling_volatility(
    returns,
    126
)


rolling_volatility_21.to_csv(
    "data/processed/rolling_volatility_21.csv"
)

rolling_volatility_63.to_csv(
    "data/processed/rolling_volatility_63.csv"
)

rolling_volatility_126.to_csv(
    "data/processed/rolling_volatility_126.csv"
)


print("\nStep 4B rolling volatility completed!")