# Portfolio Construction & Risk Platform

A multi-factor portfolio construction and risk management system: factor scoring across a 21-stock S&P 500 universe, Markowitz mean-variance optimization under realistic constraints, and a VaR/CVaR risk framework with historical stress testing. This is the fourth project in a corporate finance and quantitative portfolio, alongside [NVIDIA equity research](https://github.com/segobooking-finanz/institutional-investment-research-platform), [Nu Holdings bank valuation](https://github.com/segobooking-finanz/nubank-investment-memo), and [Mercado Libre/Rappi M&A analysis](https://github.com/segobooking-finanz/ma-transaction-analysis-platform).

---

## Why This Project Is Different

The first three projects in this portfolio valued individual companies or a single transaction. This project asks a portfolio-level question: **given a universe of stocks, how do you systematically decide what to hold, how much of each, and how risky is the result?** That requires three distinct but connected disciplines:

1. **Factor investing** — scoring stocks on systematic, well-documented drivers of return (Value, Momentum, Quality, Low Volatility) rather than single-company narratives.
2. **Portfolio optimization** — converting those scores and historical return data into actual position sizes, under constraints a real institutional mandate would impose (no shorting, position caps, sector caps).
3. **Risk management** — measuring how much the resulting portfolio could actually lose, both statistically (VaR/CVaR) and against real historical stress events.

---

## Key Findings

**The 21-stock universe** spans 8 S&P 500 sectors (Technology, Financials, Healthcare, Consumer Discretionary, Consumer Staples, Energy, Industrials, Communication Services) — a deliberate choice, since an all-tech or all-financials universe would make any "factor" just measure one sector's cycle rather than a genuine cross-sectional signal.

**Factor scoring surfaced two real-world data issues that had to be handled explicitly, not papered over:**
- Banks (JPM, BAC, GS) report no meaningful Debt-to-Equity via standard data feeds, since a bank's balance sheet structure (deposits, not corporate debt) makes the traditional ratio undefined — missing values are filled with the *sector* median, not the universe median.
- McDonald's (MCD) has negative book equity from years of aggressive share buybacks, making Price-to-Book mathematically meaningless (a literal -147x in the raw data). Rather than dropping MCD or filling with an unrelated number, Price-to-Book is excluded for MCD specifically and its Value score relies on Trailing P/E alone — a substitution that is at least conceptually defensible, unlike a silent imputation.

**Portfolio optimization confirms factor scoring out-of-sample.** Stocks identified as high "Low Volatility" scorers in the factor model (JNJ, KO, MCD, PG) are exactly the stocks the Min-Volatility optimized portfolio independently selects at maximum allowed weight — two different methods, applied separately, agreeing with each other.

**The Max Sharpe portfolio (Sharpe 1.40) materially outperforms naive equal-weighting (Sharpe 0.75) on a risk-adjusted basis** — nearly double the risk-adjusted return, the central claim mean-variance optimization is supposed to deliver.

**Risk management surfaced a real vulnerability the Sharpe ratio alone does not show.** Despite its strong historical Sharpe ratio, the Max Sharpe portfolio lost 7.7% during the 2022 rate-hike selloff and 11.0% in just 6 trading days during the April 2025 tariff-driven selloff — both periods independently verifiable against well-documented market events (the portfolio's single worst day, May 18 2022, lines up with a widely reported retail-earnings-driven market selloff). A portfolio can have an excellent historical Sharpe ratio and still carry meaningful exposure to specific macro shocks (here, likely driven by the portfolio's 15% allocations to XOM and CAT, both trade-policy-sensitive).

---

## Pipeline

```
Universe Definition (21 S&P 500 stocks, 8 sectors)
        ↓
   Data Ingestion (data_loader.py)
   - 5-year price history, fundamentals, S&P 500 benchmark
        ↓
   Factor Model (factor_model.py)
   - Value (P/E, P/B) · Momentum (12m, skip-1m) · Quality (ROE, margins, leverage) · Low Volatility
   - Composite z-score ranking across all 21 stocks
        ↓
   Portfolio Optimizer (portfolio_optimizer.py)
   - Mean-Variance Optimization (Markowitz): Max Sharpe, Min Volatility, Equal Weight
   - Constraints: no shorting, 15% max per stock, 30% max per sector
   - Full efficient frontier
        ↓
   Risk Management (risk_management.py)
   - Historical (non-parametric) VaR and CVaR/Expected Shortfall, 95% and 99% confidence
   - Historical stress testing: 2022 rate-hike selloff, April 2025 tariff selloff
```

---

## Sample Output

![Composite Factor Scores](images/composite_factor_scores.png)
![Efficient Frontier](images/efficient_frontier.png)
![VaR Distribution](images/var_distribution.png)

*(Additional charts — factor heatmap, portfolio weights comparison, stress test scenarios — are generated in `images/`.)*

---

## How to Run

```bash
# 1. Clone and enter the project
git clone https://github.com/segobooking-finanz/portfolio-construction-risk-platform.git
cd portfolio-construction-risk-platform

# 2. Create a virtual environment and install dependencies
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt

# 3. Run the pipeline in sequence
python src/data_loader.py          # Pulls 5-year prices, fundamentals, benchmark
python src/factor_model.py         # Value/Momentum/Quality/Low-Vol scoring
python src/portfolio_optimizer.py  # Markowitz optimization + efficient frontier
python src/risk_management.py      # VaR/CVaR + historical stress testing
```

All charts are saved automatically to `images/`.

---

## Technology Stack

* Python
* pandas / NumPy
* SciPy (constrained optimization — `scipy.optimize.minimize`, SLSQP)
* Matplotlib
* yfinance (price and fundamental data)

---

## Methodology Notes & Limitations

* **Expected returns use historical mean returns** (5-year annualized) as a forward-looking proxy — a well-known limitation of mean-variance optimization in practice (historical returns are a noisy and sometimes poor predictor of future returns). A production system would typically blend historical data with forward-looking views (e.g., a Black-Litterman approach) rather than relying on historical means alone.
* **Bank leverage ratios** (Debt-to-Equity) are imputed with sector medians where missing, since the metric is not meaningful for bank balance sheets — documented explicitly rather than silently filled with a universe-wide value.
* **MCD's negative book equity** is handled by excluding Price-to-Book for that stock specifically and relying on Trailing P/E for its Value score — a substitution, not a precise like-for-like replacement.
* **VaR/CVaR are calculated historically (non-parametric)**, not assuming a Normal distribution — financial returns are well-documented to have fatter tails than Normal, so historical VaR is the more defensible choice here, though it is still bounded by what occurred in the specific 5-year lookback window used.
* **Stress test periods** are limited to events that fall within the available 5-year price history (data starting ~July 2021); the COVID-19 crash (Feb–Mar 2020) predates this window and is excluded automatically rather than approximated.
* **Sector and position caps** (15% per stock, 30% per sector) are reasonable, commonly-used constraints for a long-only institutional mandate, but are illustrative choices, not derived from any specific real mandate.
* **Data source:** all financials and prices are sourced via `yfinance`, sufficient for portfolio-grade analysis but less rigorous than institutional data feeds (Bloomberg, FactSet, Axioma for factor models) used in production settings.

---

## Disclaimer

This project is an independent educational exercise prepared for portfolio purposes. It is not investment advice, does not constitute a recommendation to buy or sell any security, and should not be relied upon for any investment decision.
