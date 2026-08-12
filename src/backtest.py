import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ============================================================
# 1. Paths
# ============================================================

DATA_DIR = Path("data/processed")
FIGURES_DIR = Path("data/figures")

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. Load returns
# ============================================================

returns = pd.read_csv(
    DATA_DIR / "returns.csv",
    index_col=0,
    parse_dates=True
)


# ============================================================
# 3. Equal-weight portfolio
# ============================================================

portfolio_returns = returns.mean(axis=1)


# ============================================================
# 4. Train / Test split
# ============================================================

split_date = (
    portfolio_returns.index.min()
    + (
        portfolio_returns.index.max()
        - portfolio_returns.index.min()
    ) * 0.70
)

train = portfolio_returns[
    portfolio_returns.index <= split_date
]

test = portfolio_returns[
    portfolio_returns.index > split_date
]


# ============================================================
# 5. Out-of-sample cumulative performance
# ============================================================

test_equity = (
    1 + test
).cumprod()

buy_hold = (
    1 + test
).cumprod()


# ============================================================
# 6. Performance statistics
# ============================================================

total_return = (
    test_equity.iloc[-1] - 1
)

annualized_return = (
    (1 + total_return)
    ** (252 / len(test))
    - 1
)

annualized_volatility = (
    test.std() * np.sqrt(252)
)

sharpe_ratio = (
    annualized_return
    / annualized_volatility
)


# ============================================================
# 7. Print results
# ============================================================

print()
print("OUT-OF-SAMPLE BACKTEST")
print("======================")
print(
    f"Train period: "
    f"{train.index.min().date()} "
    f"to "
    f"{train.index.max().date()}"
)

print(
    f"Test period:  "
    f"{test.index.min().date()} "
    f"to "
    f"{test.index.max().date()}"
)

print()
print(
    f"Test total return: "
    f"{total_return:.2%}"
)

print(
    f"Annualized return: "
    f"{annualized_return:.2%}"
)

print(
    f"Annualized volatility: "
    f"{annualized_volatility:.2%}"
)

print(
    f"Sharpe ratio: "
    f"{sharpe_ratio:.2f}"
)


# ============================================================
# 8. Plot out-of-sample equity curve
# ============================================================

plt.figure(figsize=(12, 6))

plt.plot(
    test_equity,
    label="Equal-Weight Portfolio"
)

plt.axhline(
    1,
    linestyle="--",
    linewidth=1
)

plt.title(
    "Out-of-Sample Portfolio Performance"
)

plt.xlabel("Date")
plt.ylabel("Portfolio Value")

plt.legend()
plt.grid(
    True,
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "out_of_sample_backtest.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()