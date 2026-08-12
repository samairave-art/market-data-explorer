import numpy as np
import pandas as pd
from pathlib import Path
from arch import arch_model


# ============================================================
# Configuration
# ============================================================

DATA_DIR = Path("data/processed")

TRADING_DAYS = 252
EWMA_LAMBDA = 0.94

EWMA_FILE = DATA_DIR / "ewma_volatility.csv"
GARCH_FILE = DATA_DIR / "garch_volatility.csv"


# ============================================================
# Data loading
# ============================================================

def load_returns(
    file_path=DATA_DIR / "returns.csv",
):
    """Load processed return data."""

    return pd.read_csv(
        file_path,
        index_col=0,
        parse_dates=True,
    )


# ============================================================
# EWMA volatility
# ============================================================

def calculate_ewma_volatility(
    returns,
    lambda_=EWMA_LAMBDA,
    trading_days=TRADING_DAYS,
):
    """
    Calculate annualized EWMA volatility.

    Parameters
    ----------
    returns : pandas.DataFrame
        Daily asset returns.

    lambda_ : float
        EWMA decay parameter.

    trading_days : int
        Number of trading days per year.

    Returns
    -------
    pandas.DataFrame
        Annualized EWMA volatility.
    """

    if not 0 < lambda_ < 1:
        raise ValueError(
            "lambda_ must be between 0 and 1."
        )

    ewma_volatility = pd.DataFrame(
        index=returns.index,
        columns=returns.columns,
        dtype=float,
    )

    for ticker in returns.columns:

        squared_returns = returns[ticker] ** 2

        ewma_variance = (
            squared_returns
            .ewm(
                alpha=1 - lambda_,
                adjust=False,
            )
            .mean()
        )

        ewma_volatility[ticker] = (
            np.sqrt(ewma_variance)
            * np.sqrt(trading_days)
        )

    return ewma_volatility


# ============================================================
# GARCH(1,1)
# ============================================================

def calculate_garch_volatility(
    returns,
    p=1,
    q=1,
    trading_days=TRADING_DAYS,
):
    """
    Fit GARCH(p,q) models and return annualized
    conditional volatility.
    """

    garch_volatility = pd.DataFrame(
        index=returns.index,
        columns=returns.columns,
        dtype=float,
    )

    for ticker in returns.columns:

        series = (
            returns[ticker]
            .dropna()
            * 100
        )

        if len(series) < 100:
            raise ValueError(
                f"Not enough observations for {ticker}."
            )

        model = arch_model(
            series,
            mean="Constant",
            vol="GARCH",
            p=p,
            q=q,
            dist="normal",
        )

        result = model.fit(
            disp="off",
        )

        conditional_volatility = (
            result.conditional_volatility
            / 100
        )

        garch_volatility.loc[
            conditional_volatility.index,
            ticker,
        ] = (
            conditional_volatility
            * np.sqrt(trading_days)
        )

    return garch_volatility


# ============================================================
# Save results
# ============================================================

def save_volatility_results(
    ewma_volatility,
    garch_volatility,
    ewma_file=EWMA_FILE,
    garch_file=GARCH_FILE,
):
    """Save EWMA and GARCH volatility results."""

    ewma_volatility.to_csv(ewma_file)
    garch_volatility.to_csv(garch_file)


# ============================================================
# Main
# ============================================================

def main():
    """Run the complete volatility modeling pipeline."""

    print()
    print("Starting volatility modeling...")
    print()

    returns = load_returns()

    print(
        f"Loaded returns for {len(returns.columns)} stocks."
    )

    # EWMA
    ewma_volatility = calculate_ewma_volatility(
        returns,
    )

    # GARCH
    garch_volatility = calculate_garch_volatility(
        returns,
    )

    # Save
    save_volatility_results(
        ewma_volatility,
        garch_volatility,
    )

    print()
    print(
        "Volatility modeling completed successfully!"
    )

    print()
    print("EWMA saved to:")
    print(EWMA_FILE)

    print()
    print("GARCH saved to:")
    print(GARCH_FILE)

    print()
    print("Stocks modeled:")
    print(", ".join(returns.columns))

    return ewma_volatility, garch_volatility


if __name__ == "__main__":
    main()