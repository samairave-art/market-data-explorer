import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.gridspec import GridSpec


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
# 2. Load processed data
# ============================================================

prices = pd.read_csv(
    DATA_DIR / "prices.csv",
    index_col=0,
    parse_dates=True
)

returns = pd.read_csv(
    DATA_DIR / "returns.csv",
    index_col=0,
    parse_dates=True
)

risk_stats = pd.read_csv(
    DATA_DIR / "risk_statistics.csv",
    index_col=0
)

correlation = pd.read_csv(
    DATA_DIR / "correlation_matrix.csv",
    index_col=0
)


# ============================================================
# 3. Normalized performance
# ============================================================

normalized = (
    prices / prices.iloc[0]
) * 100


# ============================================================
# 4. Market information
# ============================================================

number_of_assets = len(prices.columns)

start_date = prices.index.min()
end_date = prices.index.max()

total_returns = (
    normalized.iloc[-1] / 100
) - 1

best_performer = total_returns.idxmax()
worst_performer = total_returns.idxmin()


# ============================================================
# 5. Create dashboard
# ============================================================

fig = plt.figure(
    figsize=(16, 12)
)

gs = GridSpec(
    3,
    2,
    figure=fig,
    height_ratios=[1, 2, 2]
)


# ============================================================
# 6. Dashboard title
# ============================================================

fig.suptitle(
    "Market Data Explorer",
    fontsize=20,
    fontweight="bold"
)

fig.text(
    0.5,
    0.94,
    "Quantitative Market Research Dashboard",
    ha="center",
    fontsize=11
)


# ============================================================
# 7. Market information panel
# ============================================================

ax_info = fig.add_subplot(
    gs[0, :]
)

ax_info.axis("off")

info_text = (
    f"Assets: {number_of_assets}    "
    f"Start: {start_date.date()}    "
    f"End: {end_date.date()}\n"
    f"Best historical performer: {best_performer}    "
    f"Worst historical performer: {worst_performer}"
)

ax_info.text(
    0.5,
    0.5,
    info_text,
    ha="center",
    va="center",
    fontsize=12
)


# ============================================================
# 8. Normalized performance
# ============================================================

ax_performance = fig.add_subplot(
    gs[1, 0]
)

normalized.plot(
    ax=ax_performance,
    linewidth=1
)

ax_performance.set_title(
    "Normalized Performance"
)

ax_performance.set_ylabel(
    "Value (Start = 100)"
)

ax_performance.grid(
    True,
    alpha=0.3
)


# ============================================================
# 9. Risk-return profile
# ============================================================

ax_risk = fig.add_subplot(
    gs[1, 1]
)

ax_risk.scatter(
    risk_stats["annualized_volatility"] * 100,
    risk_stats["annualized_return"] * 100
)

for ticker, row in risk_stats.iterrows():

    ax_risk.annotate(
        ticker,
        (
            row["annualized_volatility"] * 100,
            row["annualized_return"] * 100
        ),
        xytext=(5, 5),
        textcoords="offset points"
    )

ax_risk.set_title(
    "Historical Risk-Return Profile"
)

ax_risk.set_xlabel(
    "Annualized Volatility (%)"
)

ax_risk.set_ylabel(
    "Annualized Return (%)"
)

ax_risk.grid(
    True,
    alpha=0.3
)


# ============================================================
# 10. Correlation matrix
# ============================================================

ax_corr = fig.add_subplot(
    gs[2, 0]
)

image = ax_corr.imshow(
    correlation,
    vmin=-1,
    vmax=1
)

ax_corr.set_xticks(
    range(len(correlation.columns))
)

ax_corr.set_yticks(
    range(len(correlation.index))
)

ax_corr.set_xticklabels(
    correlation.columns,
    rotation=45,
    ha="right"
)

ax_corr.set_yticklabels(
    correlation.index
)

ax_corr.set_title(
    "Return Correlation"
)

fig.colorbar(
    image,
    ax=ax_corr,
    fraction=0.046,
    pad=0.04
)


# ============================================================
# 11. Sharpe ranking
# ============================================================

ax_sharpe = fig.add_subplot(
    gs[2, 1]
)

sharpe = (
    risk_stats["sharpe_ratio"]
    .sort_values(ascending=False)
)

sharpe.plot(
    kind="bar",
    ax=ax_sharpe
)

ax_sharpe.set_title(
    "Historical Sharpe Ratio"
)

ax_sharpe.set_xlabel(
    "Ticker"
)

ax_sharpe.set_ylabel(
    "Sharpe Ratio"
)

ax_sharpe.grid(
    axis="y",
    alpha=0.3
)


# ============================================================
# 12. Final layout and save
# ============================================================

plt.tight_layout(
    rect=[0, 0, 1, 0.93]
)

dashboard_path = (
    FIGURES_DIR
    / "market_research_dashboard.png"
)

plt.savefig(
    dashboard_path,
    dpi=200,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 13. Professional summary table
# ============================================================

summary = risk_stats[
    [
        "annualized_return",
        "annualized_volatility",
        "sharpe_ratio",
        "sortino_ratio",
        "max_drawdown"
    ]
].copy()

summary["total_return"] = total_returns

summary = summary.sort_values(
    "sharpe_ratio",
    ascending=False
)

summary.to_csv(
    DATA_DIR / "market_summary.csv"
)

print()
print("Dashboard created successfully!")
print(f"Saved to: {dashboard_path}")
print(f"Summary saved to: {DATA_DIR / 'market_summary.csv'}")