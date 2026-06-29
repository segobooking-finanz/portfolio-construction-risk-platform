from pathlib import Path
import pandas as pd
import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt

# -----------------------------
# Display Options
# -----------------------------
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

# -----------------------------
# Paths
# -----------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
IMAGES_DIR = ROOT_DIR / "images"
IMAGES_DIR.mkdir(exist_ok=True)

# -----------------------------
# Configuration
# -----------------------------
RISK_FREE_RATE = 0.043  # annualized, consistent with other projects in this portfolio
MAX_WEIGHT_PER_STOCK = 0.15
MAX_WEIGHT_PER_SECTOR = 0.30

# -----------------------------
# Load Data
# -----------------------------
prices = pd.read_csv(DATA_DIR / "price_history.csv", index_col=0, parse_dates=True)
factor_scores = pd.read_csv(DATA_DIR / "factor_scores.csv", index_col="Ticker")

tickers = list(prices.columns)
sectors = factor_scores["Sector"]

# -----------------------------
# Expected Returns & Covariance Matrix
# -----------------------------
daily_returns = prices.pct_change().dropna()

# Annualized expected returns (historical mean) and covariance matrix
expected_returns = daily_returns.mean() * 252
cov_matrix = daily_returns.cov() * 252

n_assets = len(tickers)

# -----------------------------
# Portfolio Statistics Functions
# -----------------------------
def portfolio_return(weights):
    return np.dot(weights, expected_returns)

def portfolio_volatility(weights):
    return np.sqrt(weights @ cov_matrix.values @ weights)

def negative_sharpe(weights):
    ret = portfolio_return(weights)
    vol = portfolio_volatility(weights)
    return -(ret - RISK_FREE_RATE) / vol

# -----------------------------
# Constraints: weights sum to 1, sector caps, no short positions
# -----------------------------
bounds = [(0, MAX_WEIGHT_PER_STOCK) for _ in range(n_assets)]

base_constraints = [
    {"type": "eq", "fun": lambda w: np.sum(w) - 1}
]

# Sector cap constraints: for each sector, sum of weights in that sector <= MAX_WEIGHT_PER_SECTOR
sector_list = sectors.unique()
for sector in sector_list:
    sector_mask = (sectors.values == sector).astype(float)
    base_constraints.append({
        "type": "ineq",
        "fun": lambda w, mask=sector_mask: MAX_WEIGHT_PER_SECTOR - np.dot(w, mask)
    })

initial_guess = np.array([1 / n_assets] * n_assets)

# -----------------------------
# Optimization 1 — Maximum Sharpe Ratio
# -----------------------------
result_max_sharpe = minimize(
    negative_sharpe, initial_guess, method="SLSQP",
    bounds=bounds, constraints=base_constraints
)
weights_max_sharpe = result_max_sharpe.x

# -----------------------------
# Optimization 2 — Minimum Volatility
# -----------------------------
result_min_vol = minimize(
    portfolio_volatility, initial_guess, method="SLSQP",
    bounds=bounds, constraints=base_constraints
)
weights_min_vol = result_min_vol.x

# -----------------------------
# Portfolio 3 — Equal Weight (naive benchmark)
# -----------------------------
weights_equal = np.array([1 / n_assets] * n_assets)

# -----------------------------
# Compile Results
# -----------------------------
portfolios = {
    "Max Sharpe": weights_max_sharpe,
    "Min Volatility": weights_min_vol,
    "Equal Weight (1/N)": weights_equal,
}

summary_rows = []
weights_table = pd.DataFrame(index=tickers)

for name, weights in portfolios.items():
    ret = portfolio_return(weights)
    vol = portfolio_volatility(weights)
    sharpe = (ret - RISK_FREE_RATE) / vol

    summary_rows.append({
        "Portfolio": name,
        "Expected Return": ret,
        "Volatility": vol,
        "Sharpe Ratio": sharpe,
    })

    weights_table[name] = weights

summary_df = pd.DataFrame(summary_rows)

# -----------------------------
# Results
# -----------------------------
print("=" * 80)
print("PORTFOLIO OPTIMIZATION RESULTS")
print(f"Constraints: max {MAX_WEIGHT_PER_STOCK:.0%} per stock, max {MAX_WEIGHT_PER_SECTOR:.0%} per sector, no short positions")
print("=" * 80)
print(summary_df.round(4).to_string(index=False))
print("=" * 80)

print("\nPORTFOLIO WEIGHTS (only showing stocks with >1% weight in any portfolio)\n")
weights_display = weights_table[(weights_table.abs() > 0.01).any(axis=1)]
weights_display = weights_display.sort_values("Max Sharpe", ascending=False)
print((weights_display * 100).round(1).to_string())

# Save results
weights_table.to_csv(DATA_DIR / "portfolio_weights.csv")
summary_df.to_csv(DATA_DIR / "portfolio_summary.csv", index=False)
print(f"\nSaved: {DATA_DIR / 'portfolio_weights.csv'}")
print(f"Saved: {DATA_DIR / 'portfolio_summary.csv'}")

# -----------------------------
# Chart 1 — Portfolio Weights Comparison (stacked/grouped bar)
# -----------------------------
plt.figure(figsize=(12, 7))
x = np.arange(len(weights_display.index))
width = 0.25

for i, (name, _) in enumerate(portfolios.items()):
    plt.bar(x + i * width, weights_display[name] * 100, width, label=name)

plt.xticks(x + width, weights_display.index, rotation=45, ha="right")
plt.ylabel("Weight (%)")
plt.title("Portfolio Weights by Strategy")
plt.legend()
plt.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(IMAGES_DIR / "portfolio_weights_comparison.png", dpi=150)
plt.close()

# -----------------------------
# Chart 2 — Efficient Frontier
# -----------------------------
# Generate the efficient frontier by minimizing volatility for a range of
# target returns, using the same constraints as the optimized portfolios.
target_returns = np.linspace(expected_returns.min(), expected_returns.max() * 0.9, 50)
frontier_volatility = []

for target in target_returns:
    constraints_frontier = base_constraints + [
        {"type": "eq", "fun": lambda w, t=target: portfolio_return(w) - t}
    ]
    result = minimize(
        portfolio_volatility, initial_guess, method="SLSQP",
        bounds=bounds, constraints=constraints_frontier
    )
    if result.success:
        frontier_volatility.append(result.fun)
    else:
        frontier_volatility.append(np.nan)

plt.figure(figsize=(9, 6))
plt.plot(frontier_volatility, target_returns, color="#1f77b4", linewidth=2, label="Efficient Frontier")

plt.scatter(portfolio_volatility(weights_max_sharpe), portfolio_return(weights_max_sharpe),
            color="#2ca02c", s=150, marker="*", label="Max Sharpe", zorder=5)
plt.scatter(portfolio_volatility(weights_min_vol), portfolio_return(weights_min_vol),
            color="#d62728", s=150, marker="*", label="Min Volatility", zorder=5)
plt.scatter(portfolio_volatility(weights_equal), portfolio_return(weights_equal),
            color="#9467bd", s=150, marker="*", label="Equal Weight", zorder=5)

# Plot individual stocks for context
individual_vols = np.sqrt(np.diag(cov_matrix.values))
plt.scatter(individual_vols, expected_returns, color="gray", alpha=0.4, s=20, label="Individual Stocks")

plt.xlabel("Volatility (Annualized)")
plt.ylabel("Expected Return (Annualized)")
plt.title("Efficient Frontier — 21-Stock Universe")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(IMAGES_DIR / "efficient_frontier.png", dpi=150)
plt.close()

print("\nPortfolio optimization charts saved successfully.")
