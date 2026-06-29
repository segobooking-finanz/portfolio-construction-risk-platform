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
# Load Data
# -----------------------------
prices = pd.read_csv(DATA_DIR / "price_history.csv", index_col=0, parse_dates=True)
fundamentals = pd.read_csv(DATA_DIR / "fundamentals.csv", index_col="Ticker")

# -----------------------------
# Handle Known Data Issues
# -----------------------------
# 1. Banks (JPM, BAC, GS) often report no Debt_to_Equity via yfinance, since
#    a bank's balance sheet structure (deposits, not corporate debt) makes
#    the traditional ratio not meaningful. Missing values are filled with
#    the SECTOR median rather than the full-universe median, since
#    Financials genuinely run higher leverage than other sectors by design.
fundamentals["Debt_to_Equity"] = fundamentals.groupby("Sector")["Debt_to_Equity"].transform(
    lambda x: x.fillna(x.median())
)

# 2. MCD has negative stockholders' equity (due to years of aggressive share
#    buybacks), which makes Price_to_Book mathematically meaningless (-147x)
#    and Return_on_Equity undefined. Rather than dropping MCD or inventing a
#    proxy number, Price_to_Book is excluded for MCD specifically and Value
#    relies on Trailing_PE alone for this stock — both measure "price paid
#    per unit of fundamental value," so this is a defensible substitution,
#    unlike filling with an unrelated universe median.
mcd_mask = fundamentals.index == "MCD"
if fundamentals.loc[mcd_mask, "Price_to_Book"].iloc[0] < 0:
    print("NOTE: MCD has negative book value (aggressive buybacks). Price_to_Book "
          "is excluded for MCD; Value score for MCD relies on Trailing_PE only.\n")
    fundamentals.loc[mcd_mask, "Price_to_Book"] = np.nan

if fundamentals.loc[mcd_mask, "Return_on_Equity"].isna().iloc[0]:
    print("NOTE: MCD has undefined ROE due to negative equity. Sector median "
          "ROE is used as a ranking placeholder for the Quality factor only.\n")
fundamentals["Return_on_Equity"] = fundamentals.groupby("Sector")["Return_on_Equity"].transform(
    lambda x: x.fillna(x.median())
)

# -----------------------------
# FACTOR 1 — VALUE
# -----------------------------
# Lower P/E and lower P/B = cheaper = higher Value score.
fundamentals["Value_PE_Score"] = -fundamentals["Trailing_PE"]
fundamentals["Value_PB_Score"] = -fundamentals["Price_to_Book"]

fundamentals["Value_PE_Z"] = (
    fundamentals["Value_PE_Score"] - fundamentals["Value_PE_Score"].mean()
) / fundamentals["Value_PE_Score"].std()

fundamentals["Value_PB_Z"] = (
    fundamentals["Value_PB_Score"] - fundamentals["Value_PB_Score"].mean()
) / fundamentals["Value_PB_Score"].std()

fundamentals["Value_Score"] = fundamentals[["Value_PE_Z", "Value_PB_Z"]].mean(axis=1, skipna=True)

# -----------------------------
# FACTOR 2 — MOMENTUM
# -----------------------------
# 12-month return, EXCLUDING the most recent month — standard academic
# convention (Jegadeesh & Titman), since the most recent month tends to
# show short-term reversal rather than continued momentum.
trading_days_per_month = 21
lookback_12m = 252
skip_recent = trading_days_per_month

momentum_scores = {}
for ticker in prices.columns:
    price_series = prices[ticker].dropna()
    if len(price_series) > lookback_12m:
        price_12m_ago = price_series.iloc[-lookback_12m]
        price_1m_ago = price_series.iloc[-skip_recent]
        momentum_scores[ticker] = (price_1m_ago / price_12m_ago) - 1
    else:
        momentum_scores[ticker] = np.nan

fundamentals["Momentum_12m_Return"] = pd.Series(momentum_scores)
fundamentals["Momentum_Z"] = (
    fundamentals["Momentum_12m_Return"] - fundamentals["Momentum_12m_Return"].mean()
) / fundamentals["Momentum_12m_Return"].std()
fundamentals["Momentum_Score"] = fundamentals["Momentum_Z"]

# -----------------------------
# FACTOR 3 — QUALITY
# -----------------------------
fundamentals["Quality_ROE_Z"] = (
    fundamentals["Return_on_Equity"] - fundamentals["Return_on_Equity"].mean()
) / fundamentals["Return_on_Equity"].std()

fundamentals["Quality_Margin_Z"] = (
    fundamentals["Profit_Margins"] - fundamentals["Profit_Margins"].mean()
) / fundamentals["Profit_Margins"].std()

fundamentals["Quality_Leverage_Z"] = (
    -fundamentals["Debt_to_Equity"] - (-fundamentals["Debt_to_Equity"]).mean()
) / (-fundamentals["Debt_to_Equity"]).std()

fundamentals["Quality_Score"] = fundamentals[
    ["Quality_ROE_Z", "Quality_Margin_Z", "Quality_Leverage_Z"]
].mean(axis=1)

# -----------------------------
# FACTOR 4 — LOW VOLATILITY
# -----------------------------
daily_returns = prices.pct_change().dropna()
annualized_vol = daily_returns.std() * np.sqrt(252)

fundamentals["Annualized_Volatility"] = annualized_vol
fundamentals["LowVol_Z"] = (
    -fundamentals["Annualized_Volatility"] - (-fundamentals["Annualized_Volatility"]).mean()
) / (-fundamentals["Annualized_Volatility"]).std()
fundamentals["LowVol_Score"] = fundamentals["LowVol_Z"]

# -----------------------------
# COMPOSITE FACTOR SCORE
# -----------------------------
fundamentals["Composite_Score"] = fundamentals[
    ["Value_Score", "Momentum_Score", "Quality_Score", "LowVol_Score"]
].mean(axis=1)

fundamentals_sorted = fundamentals.sort_values("Composite_Score", ascending=False)

# -----------------------------
# Results
# -----------------------------
print("=" * 100)
print("FACTOR MODEL — 21-Stock Universe")
print("=" * 100)
print(fundamentals_sorted[
    ["Sector", "Value_Score", "Momentum_Score", "Quality_Score", "LowVol_Score", "Composite_Score"]
].round(2))
print("=" * 100)

fundamentals.to_csv(DATA_DIR / "factor_scores.csv")
print(f"\nSaved: {DATA_DIR / 'factor_scores.csv'}")

# -----------------------------
# Chart — Composite Factor Score by Stock
# -----------------------------
plt.figure(figsize=(11, 7))
colors = ["#2ca02c" if v >= 0 else "#d62728" for v in fundamentals_sorted["Composite_Score"]]
plt.barh(fundamentals_sorted.index, fundamentals_sorted["Composite_Score"], color=colors)
plt.axvline(0, color="black", linewidth=1)
plt.title("Composite Factor Score by Stock\n(Value + Momentum + Quality + Low Volatility, equal-weighted)")
plt.xlabel("Composite Z-Score")
plt.gca().invert_yaxis()
plt.grid(True, axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(IMAGES_DIR / "composite_factor_scores.png", dpi=150)
plt.close()

# -----------------------------
# Chart — Factor Score Heatmap (stocks x factors)
# -----------------------------
fig, ax = plt.subplots(figsize=(8, 10))
factor_matrix = fundamentals_sorted[["Value_Score", "Momentum_Score", "Quality_Score", "LowVol_Score"]]
im = ax.imshow(factor_matrix.values, cmap="RdYlGn", aspect="auto", vmin=-2, vmax=2)

ax.set_xticks(range(4))
ax.set_xticklabels(["Value", "Momentum", "Quality", "Low Vol"])
ax.set_yticks(range(len(factor_matrix)))
ax.set_yticklabels(factor_matrix.index)

for i in range(factor_matrix.shape[0]):
    for j in range(factor_matrix.shape[1]):
        ax.text(j, i, f"{factor_matrix.values[i,j]:.1f}", ha="center", va="center", fontsize=8)

ax.set_title("Factor Score Heatmap by Stock")
fig.colorbar(im, ax=ax, label="Z-Score")
plt.tight_layout()
plt.savefig(IMAGES_DIR / "factor_heatmap.png", dpi=150)
plt.close()

print("\nFactor model charts saved successfully.")
