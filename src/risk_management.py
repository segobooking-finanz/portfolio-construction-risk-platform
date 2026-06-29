from pathlib import Path
import pandas as pd
import numpy as np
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
CONFIDENCE_LEVELS = [0.95, 0.99]
PORTFOLIO_VALUE = 1_000_000  # $1M notional, for dollar-denominated VaR figures

STRESS_PERIODS = {
    "COVID Crash (Feb-Mar 2020)": ("2020-02-19", "2020-03-23"),
    "2022 Rate Hike Selloff (Jan-Jun 2022)": ("2022-01-03", "2022-06-16"),
    "2025 Tariff Selloff (Apr 2025)": ("2025-04-01", "2025-04-08"),
}

# -----------------------------
# Load Data
# -----------------------------
prices = pd.read_csv(DATA_DIR / "price_history.csv", index_col=0, parse_dates=True)

# Ensure the index is a proper datetime index (not strings). This is a
# defensive safeguard — parse_dates=True above is not always sufficient
# when a CSV mixes data types or has many leading NaNs across columns.
prices.index = pd.to_datetime(prices.index, utc=True).tz_localize(None)

weights_table = pd.read_csv(DATA_DIR / "portfolio_weights.csv", index_col=0)

weights = weights_table["Max Sharpe"]
weights = weights.reindex(prices.columns).fillna(0)

# -----------------------------
# Portfolio Historical Returns
# -----------------------------
daily_returns = prices.pct_change().dropna()
portfolio_returns = daily_returns.dot(weights)

# -----------------------------
# Historical VaR & CVaR (Expected Shortfall)
# -----------------------------
var_results = {}
cvar_results = {}

for confidence in CONFIDENCE_LEVELS:
    percentile = (1 - confidence) * 100
    var = -np.percentile(portfolio_returns, percentile)
    losses_beyond_var = portfolio_returns[portfolio_returns <= -var]
    cvar = -losses_beyond_var.mean()

    var_results[confidence] = var
    cvar_results[confidence] = cvar

# -----------------------------
# Results — VaR / CVaR
# -----------------------------
print("=" * 80)
print("RISK MANAGEMENT — Max Sharpe Portfolio")
print(f"Notional Portfolio Value: ${PORTFOLIO_VALUE:,.0f}")
print("=" * 80)
print(f"{'Confidence':<12}{'1-Day VaR (%)':<18}{'1-Day VaR ($)':<18}{'1-Day CVaR (%)':<18}{'1-Day CVaR ($)'}")
for confidence in CONFIDENCE_LEVELS:
    var_pct = var_results[confidence]
    cvar_pct = cvar_results[confidence]
    print(f"{confidence:<12.0%}{var_pct:<18.2%}${var_pct*PORTFOLIO_VALUE:<17,.0f}{cvar_pct:<18.2%}${cvar_pct*PORTFOLIO_VALUE:,.0f}")
print("=" * 80)

print("\nINTERPRETATION:")
print(f"At 95% confidence, the portfolio is not expected to lose more than "
      f"{var_results[0.95]:.2%} (${var_results[0.95]*PORTFOLIO_VALUE:,.0f}) in a single day, 95% of the time.")
print(f"In the worst 5% of days, the AVERAGE loss (CVaR) is {cvar_results[0.95]:.2%} "
      f"(${cvar_results[0.95]*PORTFOLIO_VALUE:,.0f}) — this is the number that matters")
print("for understanding tail risk, since VaR alone says nothing about how bad the tail actually is.")

# -----------------------------
# Stress Testing — Historical Scenario Analysis
# -----------------------------
print("\n" + "=" * 80)
print("STRESS TESTING — Historical Scenario Analysis")
print(f"Available data range: {portfolio_returns.index.min().strftime('%Y-%m-%d')} to "
      f"{portfolio_returns.index.max().strftime('%Y-%m-%d')}")
print("=" * 80)

stress_results = []

for scenario_name, (start_date, end_date) in STRESS_PERIODS.items():
    try:
        scenario_returns = portfolio_returns.loc[start_date:end_date]
        if len(scenario_returns) == 0:
            print(f"\n{scenario_name}: No data available in this date range — skipped.")
            continue

        cumulative_return = (1 + scenario_returns).prod() - 1
        worst_day = scenario_returns.min()
        worst_day_date = pd.Timestamp(scenario_returns.idxmin())

        stress_results.append({
            "Scenario": scenario_name,
            "Period Return": cumulative_return,
            "Worst Single Day": worst_day,
            "Worst Day Date": worst_day_date.strftime("%Y-%m-%d"),
            "Dollar Impact ($1M notional)": cumulative_return * PORTFOLIO_VALUE,
            "Trading Days in Window": len(scenario_returns),
        })
    except Exception as e:
        print(f"\n{scenario_name}: Error processing — {e}")

stress_df = pd.DataFrame(stress_results)
print(stress_df.to_string(index=False))
print("=" * 80)

stress_df.to_csv(DATA_DIR / "stress_test_results.csv", index=False)
var_cvar_df = pd.DataFrame({
    "Confidence": CONFIDENCE_LEVELS,
    "VaR_pct": [var_results[c] for c in CONFIDENCE_LEVELS],
    "CVaR_pct": [cvar_results[c] for c in CONFIDENCE_LEVELS],
})
var_cvar_df.to_csv(DATA_DIR / "var_cvar_results.csv", index=False)

print(f"\nSaved: {DATA_DIR / 'stress_test_results.csv'}")
print(f"Saved: {DATA_DIR / 'var_cvar_results.csv'}")

# -----------------------------
# Chart 1 — Return Distribution with VaR/CVaR Marked
# -----------------------------
plt.figure(figsize=(10, 6))
plt.hist(portfolio_returns * 100, bins=80, color="#1f77b4", alpha=0.75, edgecolor="white")

plt.axvline(-var_results[0.95] * 100, color="orange", linestyle="--", linewidth=2,
            label=f"95% VaR ({-var_results[0.95]:.2%})")
plt.axvline(-var_results[0.99] * 100, color="red", linestyle="--", linewidth=2,
            label=f"99% VaR ({-var_results[0.99]:.2%})")
plt.axvline(-cvar_results[0.95] * 100, color="darkred", linestyle=":", linewidth=2,
            label=f"95% CVaR ({-cvar_results[0.95]:.2%})")

plt.title("Max Sharpe Portfolio — Daily Return Distribution\n(5-Year Historical, with VaR/CVaR Thresholds)")
plt.xlabel("Daily Return (%)")
plt.ylabel("Frequency")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(IMAGES_DIR / "var_distribution.png", dpi=150)
plt.close()

# -----------------------------
# Chart 2 — Stress Test Scenario Comparison
# -----------------------------
if len(stress_df) > 0:
    plt.figure(figsize=(9, 6))
    colors = ["#d62728" if v < 0 else "#2ca02c" for v in stress_df["Period Return"]]
    plt.bar(stress_df["Scenario"], stress_df["Period Return"] * 100, color=colors)
    plt.axhline(0, color="black", linewidth=1)
    plt.title("Max Sharpe Portfolio — Performance During Historical Stress Periods")
    plt.ylabel("Cumulative Return (%)")
    plt.xticks(rotation=15, ha="right")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "stress_test_scenarios.png", dpi=150)
    plt.close()

print("\nRisk management charts saved successfully.")
