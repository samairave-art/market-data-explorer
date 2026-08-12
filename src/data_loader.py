# STEP 3D — Professional Market Research Dashboard

This is the **final sub-step of Step 3**.

We've created individual charts. Now we turn them into something that looks like a **real quantitative research report**.

The objective is:

> **One professional dashboard that summarizes the entire 10-stock universe.**

---

# 1. What we're building

Instead of opening:

```text
price_history.png
normalized_performance.png
rolling_volatility.png
drawdown.png
rolling_var.png
correlation_matrix.png
risk_return_scatter.png
sharpe_ranking.png
```

one by one, we'll create a single dashboard:

```text
┌─────────────────────────────────────────────┐
│        MARKET DATA EXPLORER                 │
│        Quantitative Research Dashboard      │
├─────────────────────────────────────────────┤
│ Assets: 10       Start: ...   End: ...      │
├─────────────────────────────────────────────┤
│                                             │
│       NORMALIZED PERFORMANCE               │
│                                             │
├──────────────────────┬──────────────────────┤
│ RISK / RETURN        │ SHARPE RANKING       │
│                      │                      │
├──────────────────────┴──────────────────────┤
│                                             │
│          CORRELATION MATRIX                 │
│                                             │
├─────────────────────────────────────────────┤
│                                             │
│             DRAWDOWN                        │
│                                             │
└─────────────────────────────────────────────┘
```

This will make the project feel much more like a **quant research tool**.

---

# 2. Why a dashboard?

A professional quant doesn't necessarily want 20 individual charts.

They want:

> **A fast way to understand the state of the market.**

A dashboard allows us to answer:

* What happened?
* Which stocks performed best?
* Which are most volatile?
* Which have the largest drawdowns?
* Which assets move together?
* Which have attractive historical risk-adjusted performance?

---

# 3. Create a new file

Our structure becomes:

```text
market-data-explorer/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── figures/
│
├── src/
│   ├── data_loader.py
│   ├── returns.py
│   ├── visualize.py
│   └── dashboard.py       ← NEW
│
├── requirements.txt
└── README.md
```

Create:

```text
src/dashboard.py
```

---

# 4. Imports

At the top:

```python
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
```

We'll use our existing processed data rather than downloading anything again.

---

# 5. Load the data

Add:

```python
DATA_DIR = Path("data/processed")
FIGURES_DIR = Path("data/figures")

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)
```

Then:

```python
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
```

---

# 6. First: create the normalized performance data

```python
normalized = (
    prices / prices.iloc[0]
) * 100
```

Now every stock begins at:

```text
100
```

This is what we'll use for the main performance chart.

---

# 7. Create the dashboard figure

We'll use a larger canvas:

```python
fig = plt.figure(
    figsize=(16, 12)
)
```

We're going to divide the dashboard into sections.

For now, we'll use Matplotlib's `GridSpec`.

Add:

```python
from matplotlib.gridspec import GridSpec
```

Then:

```python
fig = plt.figure(
    figsize=(16, 12)
)

gs = GridSpec(
    3,
    2,
    figure=fig,
    height_ratios=[1, 2, 2]
)
```

---

# 8. Dashboard title

Add:

```python
fig.suptitle(
    "Market Data Explorer",
    fontsize=20,
    fontweight="bold"
)
```

And:

```python
fig.text(
    0.5,
    0.94,
    "Quantitative Market Research Dashboard",
    ha="center",
    fontsize=11
)
```

---

# 9. Panel 1 — Market information

We want basic metadata.

Calculate:

```python
number_of_assets = len(
    prices.columns
)

start_date = prices.index.min()

end_date = prices.index.max()
```

Then identify the best historical performer:

```python
total_returns = (
    normalized.iloc[-1] / 100
) - 1

best_performer = (
    total_returns.idxmax()
)

worst_performer = (
    total_returns.idxmin()
)
```

---

# 10. Display the information

Create:

```python
ax_info = fig.add_subplot(
    gs[0, :]
)

ax_info.axis("off")
```

Then:

```python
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
```

---

# 11. Panel 2 — Normalized performance

Create:

```python
ax_performance = fig.add_subplot(
    gs[1, 0]
)
```

Plot:

```python
normalized.plot(
    ax=ax_performance,
    linewidth=1
)
```

Then:

```python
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
```

---

# 12. Panel 3 — Risk-return

Create:

```python
ax_risk = fig.add_subplot(
    gs[1, 1]
)
```

Plot:

```python
ax_risk.scatter(
    risk_stats[
        "annualized_volatility"
    ] * 100,
    risk_stats[
        "annualized_return"
    ] * 100
)
```

Then annotate:

```python
for ticker, row in risk_stats.iterrows():

    ax_risk.annotate(
        ticker,
        (
            row[
                "annualized_volatility"
            ] * 100,

            row[
                "annualized_return"
            ] * 100
        ),
        xytext=(5, 5),
        textcoords="offset points"
    )
```

Labels:

```python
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
```

---

# 13. Panel 4 — Correlation matrix

Create:

```python
ax_corr = fig.add_subplot(
    gs[2, 0]
)
```

Then:

```python
image = ax_corr.imshow(
    correlation,
    vmin=-1,
    vmax=1
)
```

Set labels:

```python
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
```

And:

```python
ax_corr.set_title(
    "Return Correlation"
)
```

---

# 14. Add the correlation color scale

```python
fig.colorbar(
    image,
    ax=ax_corr,
    fraction=0.046,
    pad=0.04
)
```

Now the user can understand the strength of the relationship visually.

---

# 15. Panel 5 — Sharpe ranking

Create:

```python
ax_sharpe = fig.add_subplot(
    gs[2, 1]
)
```

Sort:

```python
sharpe = (
    risk_stats[
        "sharpe_ratio"
    ]
    .sort_values(
        ascending=False
    )
)
```

Plot:

```python
sharpe.plot(
    kind="bar",
    ax=ax_sharpe
)
```

Then:

```python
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
```

---

# 16. Final layout

At the end:

```python
plt.tight_layout(
    rect=[0, 0, 1, 0.93]
)
```

Then save:

```python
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
```

---

# 17. Run it

From your project root:

```bash
python src/dashboard.py
```

You should get:

```text
data/
└── figures/
    └── market_research_dashboard.png
```

---

# 18. But here's the important part

Don't just look at whether the dashboard appears.

**Read it like a quant.**

Start at the top:

### Question 1

What was the observation period?

```text
Start → End
```

Because every statistic depends on the sample.

---

### Question 2

Who was the best performer?

Look at:

```text
Normalized Performance
```

Then verify it against:

```text
Risk Statistics
```

---

### Question 3

Was the best performer also the riskiest?

Look at:

```text
Risk-return scatter
```

This prevents us from confusing:

> high return

with:

> good risk-adjusted performance.

---

### Question 4

Did the stocks provide diversification?

Look at:

```text
Correlation matrix
```

High correlations mean the universe may contain less independent risk than it appears.

---

### Question 5

Which stocks had the best historical risk-adjusted performance?

Look at:

```text
Sharpe ranking
```

Then remember:

> Historical Sharpe is descriptive, not a guarantee of future performance.

---

# 19. Add a professional summary table

The dashboard is visual, but we also want a machine-readable summary.

Create:

```python
summary = risk_stats[
    [
        "annualized_return",
        "annualized_volatility",
        "sharpe_ratio",
        "sortino_ratio",
        "max_drawdown"
    ]
].copy()
```

Add:

```python
summary["total_return"] = (
    total_returns
)
```

Then:

```python
summary = summary.sort_values(
    "sharpe_ratio",
    ascending=False
)
```

Save:

```python
summary.to_csv(
    DATA_DIR
    / "market_summary.csv"
)
```

---

# 20. Now your processed data becomes much more professional

```text
data/
├── raw/
│
├── processed/
│   ├── prices.csv
│   ├── returns.csv
│   ├── return_statistics.csv
│   ├── risk_statistics.csv
│   ├── rolling_var.csv
│   ├── validation_report.csv
│   ├── correlation_matrix.csv
│   └── market_summary.csv
│
└── figures/
    ├── price_history.png
    ├── normalized_performance.png
    ├── cumulative_returns.png
    ├── rolling_volatility.png
    ├── drawdown.png
    ├── rolling_var.png
    ├── correlation_matrix.png
    ├── risk_return_scatter.png
    ├── sharpe_ranking.png
    └── market_research_dashboard.png
```

This is starting to resemble a genuine research pipeline.

---

# 21. One important professional improvement

Right now we have:

```text
data_loader.py
returns.py
visualize.py
dashboard.py
```

But there is some duplicated logic.

For example, both `visualize.py` and `dashboard.py` know where files are stored.

That's not ideal.

Later, in **Step 5**, we'll refactor the project into a cleaner architecture:

```text
src/
├── config.py
├── data/
├── analytics/
├── visualization/
├── reporting/
└── main.py
```

But **don't refactor yet**.

At this stage, you're learning the pipeline first.

---

# 22. What Step 3 has taught you

You've now completed:

## 3A — Performance visualization

```text
Price
Normalized price
Cumulative return
```

## 3B — Risk visualization

```text
Rolling volatility
Drawdown
Rolling VaR
```

## 3C — Cross-sectional analysis

```text
Correlation
Risk-return
Sharpe ranking
```

## 3D — Research dashboard

```text
Performance
Risk
Relationships
Summary
```

So:

[
\boxed{\text{STEP 3 COMPLETE}}
]

---

# 23. The complete project so far

```text
REAL MARKET DATA
       │
       ▼
┌──────────────────┐
│  DATA ACQUISITION│
└────────┬─────────┘
         ▼
      PRICES
         │
         ▼
┌──────────────────┐
│ RETURN & RISK     │
│ ENGINE            │
└────────┬─────────┘
         │
         ├── Returns
         ├── Volatility
         ├── Sharpe
         ├── Sortino
         ├── Drawdown
         ├── VaR
         └── ES
         │
         ▼
┌──────────────────┐
│ VISUAL ANALYTICS │
└────────┬─────────┘
         │
         ├── Performance
         ├── Risk
         ├── Correlation
         ├── Risk/Return
         └── Dashboard
         │
         ▼
      NEXT STAGE
```

# STEP 4 — Quantitative Analysis

Now we move from **describing the market** to **actually modeling it**.

This is where your actuarial background becomes especially useful.

We'll build Step 4 in four parts:

### 4A — Distribution & statistical analysis

We'll investigate:

[
E[R],\quad Var(R),\quad Skewness,\quad Kurtosis
]

and test whether returns behave like a normal distribution.

### 4B — Volatility & risk modeling

We'll investigate volatility clustering and eventually build a proper volatility model.

### 4C — Relationships & factor analysis

We'll investigate market relationships and introduce benchmark/factor-based analysis.

### 4D — Backtesting & research conclusions

We'll establish proper out-of-sample thinking and avoid **look-ahead bias**, **survivorship bias**, and other mistakes that make backtests look much better than reality.

This is where the project starts moving from a **market data explorer** toward a **real quant research system**.

When you're ready, say **`NEXT 4A`**.
