import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# --------------------------------
# CONFIGURATION
# --------------------------------

TRADING_DAYS = 252

PRICES_FILE = "data/processed/prices.csv"
RETURNS_FILE = "data/processed/returns.csv"
ROLLING_VAR_FILE = "data/processed/rolling_var.csv"
RISK_STATS_FILE = "data/processed/risk_statistics.csv"
CORRELATION_FILE = "data/processed/correlation_matrix.csv"

FIGURES_DIR = Path("data/figures")
FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# --------------------------------
# LOAD DATA
# --------------------------------

prices = pd.read_csv(
    PRICES_FILE,
    index_col=0,
    parse_dates=True
)

returns = pd.read_csv(
    RETURNS_FILE,
    index_col=0,
    parse_dates=True
)

rolling_var = pd.read_csv(
    ROLLING_VAR_FILE,
    index_col=0,
    parse_dates=True
)


# --------------------------------
# NORMALIZE PRICES
# --------------------------------

def normalize_prices(prices):
    """
    Normalize all prices to 100
    at the beginning of the period.
    """

    return (
        prices
        / prices.iloc[0]
    ) * 100


# --------------------------------
# CUMULATIVE RETURNS
# --------------------------------

def calculate_cumulative_returns(returns):
    """
    Calculate cumulative returns
    from simple daily returns.
    """

    return (
        1 + returns
    ).cumprod() - 1


# --------------------------------
# ROLLING VOLATILITY
# --------------------------------

def calculate_rolling_volatility(
    returns,
    window=TRADING_DAYS
):
    """
    Calculate rolling annualized volatility.
    """

    return (
        returns
        .rolling(window)
        .std()
        * (TRADING_DAYS ** 0.5)
    )
# --------------------------------
# CORRELATION
# --------------------------------

def calculate_correlation_matrix(returns):
    """Calculate Pearson correlation matrix."""
    return returns.corr()

# --------------------------------
# DRAWDOWN
# --------------------------------

def calculate_drawdown(returns):
    """
    Calculate historical drawdown.
    """

    wealth = (
        1 + returns
    ).cumprod()

    running_max = (
        wealth
        .cummax()
    )

    return (
        wealth
        / running_max
    ) - 1


# --------------------------------
# CHART 1: PRICE HISTORY
# --------------------------------

def plot_price_history(prices):

    ax = prices.plot(
        figsize=(12, 7),
        linewidth=1
    )

    ax.set_title(
        "Historical Stock Prices"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Adjusted Price")

    ax.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "price_history.png",
        dpi=150
    )

    plt.show()
    plt.close()


# --------------------------------
# CHART 2: NORMALIZED PERFORMANCE
# --------------------------------

def plot_normalized_prices(
    normalized_prices
):

    ax = normalized_prices.plot(
        figsize=(12, 7),
        linewidth=1
    )

    ax.set_title(
        "Normalized Stock Performance"
    )

    ax.set_xlabel("Date")

    ax.set_ylabel(
        "Normalized Price (Start = 100)"
    )

    ax.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR
        / "normalized_performance.png",
        dpi=150
    )

    plt.show()
    plt.close()


# --------------------------------
# CHART 3: CUMULATIVE RETURNS
# --------------------------------

def plot_cumulative_returns(
    cumulative_returns
):

    ax = (
        cumulative_returns * 100
    ).plot(
        figsize=(12, 7),
        linewidth=1
    )

    ax.set_title(
        "Cumulative Returns"
    )

    ax.set_xlabel("Date")

    ax.set_ylabel(
        "Cumulative Return (%)"
    )

    ax.axhline(
        0,
        linewidth=0.8
    )

    ax.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR
        / "cumulative_returns.png",
        dpi=150
    )

    plt.show()
    plt.close()


# --------------------------------
# CHART 4: SINGLE STOCK
# --------------------------------

def plot_single_stock(
    prices,
    ticker
):

    if ticker not in prices.columns:
        raise ValueError(
            f"{ticker} not found in price data."
        )

    ax = prices[ticker].plot(
        figsize=(12, 6),
        linewidth=1
    )

    ax.set_title(
        f"{ticker} Price History"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Adjusted Price")

    ax.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR
        / f"{ticker}_price_history.png",
        dpi=150
    )

    plt.show()
    plt.close()


# --------------------------------
# CHART 5: ROLLING VOLATILITY
# --------------------------------

def plot_rolling_volatility(
    rolling_volatility
):

    ax = rolling_volatility.plot(
        figsize=(12, 7),
        linewidth=1
    )

    ax.set_title(
        "Rolling Annualized Volatility"
    )

    ax.set_xlabel("Date")

    ax.set_ylabel(
        "Annualized Volatility"
    )

    ax.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR
        / "rolling_volatility.png",
        dpi=150
    )

    plt.show()
    plt.close()


# --------------------------------
# CHART 6: DRAWDOWN
# --------------------------------

def plot_drawdown(
    drawdown
):

    ax = (
        drawdown * 100
    ).plot(
        figsize=(12, 7),
        linewidth=1
    )

    ax.set_title(
        "Historical Drawdown"
    )

    ax.set_xlabel("Date")

    ax.set_ylabel(
        "Drawdown (%)"
    )

    ax.axhline(
        0,
        linewidth=0.8
    )

    ax.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR
        / "drawdown.png",
        dpi=150
    )

    plt.show()
    plt.close()


# --------------------------------
# CHART 7: ROLLING VaR
# --------------------------------
full_stats = pd.read_csv(
    RISK_STATS_FILE,
    index_col=0
)
def plot_rolling_var(
    rolling_var
):

    ax = (
        rolling_var * 100
    ).plot(
        figsize=(12, 7),
        linewidth=1
    )

    ax.set_title(
        "Rolling Historical VaR (95%)"
    )

    ax.set_xlabel("Date")

    ax.set_ylabel(
        "VaR (%)"
    )

    ax.axhline(
        0,
        linewidth=0.8
    )

    ax.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR
        / "rolling_var.png",
        dpi=150
    )

    plt.show()
    plt.close()


# --------------------------------
# MAIN
# --------------------------------

if __name__ == "__main__":

    print("\nCreating price history chart...")

    plot_price_history(prices)

    print(
        "Saved:",
        FIGURES_DIR / "price_history.png"
    )


    print("\nCreating normalized performance chart...")

    normalized_prices = normalize_prices(
        prices
    )

    plot_normalized_prices(
        normalized_prices
    )

    print(
        "Saved:",
        FIGURES_DIR / "normalized_performance.png"
    )


    print("\nCreating cumulative returns chart...")

    cumulative_returns = (
        calculate_cumulative_returns(
            returns
        )
    )

    plot_cumulative_returns(
        cumulative_returns
    )

    print(
        "Saved:",
        FIGURES_DIR / "cumulative_returns.png"
    )


    print("\nCreating AAPL individual chart...")

    plot_single_stock(
        prices,
        "AAPL"
    )

    print(
        "Saved:",
        FIGURES_DIR / "AAPL_price_history.png"
    )


    print("\nCreating rolling volatility chart...")

    rolling_volatility = (
        calculate_rolling_volatility(
            returns
        )
    )

    plot_rolling_volatility(
        rolling_volatility
    )

    print(
        "Saved:",
        FIGURES_DIR / "rolling_volatility.png"
    )


    print("\nCreating drawdown chart...")

    drawdown = calculate_drawdown(
        returns
    )

    plot_drawdown(
        drawdown
    )

    print(
        "Saved:",
        FIGURES_DIR / "drawdown.png"
    )


    print("\nCreating rolling VaR chart...")

    plot_rolling_var(
        rolling_var
    )

    print(
        "Saved:",
        FIGURES_DIR / "rolling_var.png"
    )


    print("\nVisualization complete!")
        # --------------------------------
    # STEP 3C: CORRELATION
    # --------------------------------

    print("\nCreating correlation matrix...")

    correlation_matrix = (
        calculate_correlation_matrix(
            returns
        )
    )

    correlation_matrix.to_csv(
        CORRELATION_FILE
    )

    plot_correlation_matrix(
        correlation_matrix
    )

    print(
        "Saved:",
        FIGURES_DIR / "correlation_matrix.png"
    )

    # --------------------------------
    # STEP 3C: RISK-RETURN
    # --------------------------------

    print("\nCreating risk-return scatter...")

    plot_risk_return(
        full_stats
    )

    print(
        "Saved:",
        FIGURES_DIR / "risk_return_scatter.png"
    )

    # --------------------------------
    # STEP 3C: SHARPE RANKING
    # --------------------------------

    print("\nCreating Sharpe ranking...")

    sharpe_ranking = (
        full_stats["sharpe_ratio"]
        .sort_values(
            ascending=False
        )
    )

    plot_sharpe_ranking(
        sharpe_ranking
    )

    print(
        "Saved:",
        FIGURES_DIR / "sharpe_ranking.png"
    )
    if __name__ == "__main__":

     print("\nCreating price history chart...")
    plot_price_history(prices)

    print("\nCreating normalized performance chart...")
    normalized_prices = normalize_prices(prices)
    plot_normalized_prices(normalized_prices)

    print("\nCreating cumulative returns chart...")
    cumulative_returns = calculate_cumulative_returns(returns)
    plot_cumulative_returns(cumulative_returns)

    print("\nCreating AAPL individual chart...")
    plot_single_stock(prices, "AAPL")

    print("\nCreating rolling volatility chart...")
    rolling_volatility = calculate_rolling_volatility(returns)
    plot_rolling_volatility(rolling_volatility)

    print("\nCreating drawdown chart...")
    drawdown = calculate_drawdown(returns)
    plot_drawdown(drawdown)

    print("\nCreating rolling VaR chart...")
    plot_rolling_var(rolling_var)

    # --------------------------------
    # STEP 3C
    # --------------------------------

    print("\nCreating correlation matrix...")

    correlation_matrix = (
        calculate_correlation_matrix(
            returns
        )
    )

    correlation_matrix.to_csv(
        CORRELATION_FILE
    )

    plot_correlation_matrix(
        correlation_matrix
    )

    print(
        "Saved:",
        FIGURES_DIR / "correlation_matrix.png"
    )

    print("\nCreating risk-return scatter...")

    plot_risk_return(
        full_stats
    )

    print(
        "Saved:",
        FIGURES_DIR / "risk_return_scatter.png"
    )

    print("\nCreating Sharpe ranking...")

    sharpe_ranking = (
        full_stats["sharpe_ratio"]
        .sort_values(
            ascending=False
        )
    )

    plot_sharpe_ranking(
        sharpe_ranking
    )

    print(
        "Saved:",
        FIGURES_DIR / "sharpe_ranking.png"
    )

    print("\nVisualization complete!")

    # --------------------------------
# CHART 8: CORRELATION MATRIX
# --------------------------------

def plot_correlation_matrix(correlation_matrix):

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    image = ax.imshow(
        correlation_matrix,
        vmin=-1,
        vmax=1
    )

    ax.set_xticks(
        range(len(correlation_matrix.columns))
    )

    ax.set_yticks(
        range(len(correlation_matrix.index))
    )

    ax.set_xticklabels(
        correlation_matrix.columns,
        rotation=45,
        ha="right"
    )

    ax.set_yticklabels(
        correlation_matrix.index
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Correlation"
    )

    ax.set_title(
        "Stock Return Correlation Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "correlation_matrix.png",
        dpi=150
    )

    plt.show()
    plt.close()
    # --------------------------------
# CHART 9: RISK-RETURN
# --------------------------------

def plot_risk_return(risk_stats):

    fig, ax = plt.subplots(
        figsize=(11, 7)
    )

    ax.scatter(
        risk_stats["annualized_volatility"] * 100,
        risk_stats["annualized_return"] * 100
    )

    for ticker, row in risk_stats.iterrows():

        label = (
            f"{ticker}\n"
            f"Sharpe={row['sharpe_ratio']:.2f}"
        )

        ax.annotate(
            label,
            (
                row["annualized_volatility"] * 100,
                row["annualized_return"] * 100
            ),
            xytext=(5, 5),
            textcoords="offset points"
        )

    ax.set_title(
        "Historical Risk-Return Profile"
    )

    ax.set_xlabel(
        "Annualized Volatility (%)"
    )

    ax.set_ylabel(
        "Annualized Return (%)"
    )

    ax.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "risk_return_scatter.png",
        dpi=150
    )

    plt.show()
    plt.close()
    # --------------------------------
# CHART 10: SHARPE RANKING
# --------------------------------

def plot_sharpe_ranking(sharpe_ranking):

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    sharpe_ranking.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title(
        "Historical Sharpe Ratio by Stock"
    )

    ax.set_xlabel(
        "Ticker"
    )

    ax.set_ylabel(
        "Sharpe Ratio"
    )

    ax.axhline(
        0,
        linewidth=0.8
    )

    ax.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "sharpe_ranking.png",
        dpi=150
    )

    plt.show()
    plt.close()
    from scipy.stats import norm, probplot


def plot_return_distribution(returns, ticker):

    series = (
        returns[ticker]
        .dropna()
    )

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    # Empirical distribution
    ax.hist(
        series,
        bins=60,
        density=True
    )

    # Normal distribution with same mean and std
    mu = series.mean()
    sigma = series.std()

    x = np.linspace(
        series.min(),
        series.max(),
        500
    )

    normal_density = norm.pdf(
        x,
        mu,
        sigma
    )

    ax.plot(
        x,
        normal_density,
        linewidth=2
    )

    ax.set_title(
        f"{ticker} Daily Return Distribution"
    )

    ax.set_xlabel(
        "Daily Return"
    )

    ax.set_ylabel(
        "Density"
    )

    ax.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR
        / f"{ticker}_return_distribution.png",
        dpi=150
    )

    plt.show()


def plot_qq(returns, ticker):

    series = (
        returns[ticker]
        .dropna()
    )

    fig, ax = plt.subplots(
        figsize=(8, 8)
    )

    probplot(
        series,
        dist="norm",
        plot=ax
    )

    ax.set_title(
        f"{ticker} Normal Q-Q Plot"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR
        / f"{ticker}_qq_plot.png",
        dpi=150
    )

    plt.show()