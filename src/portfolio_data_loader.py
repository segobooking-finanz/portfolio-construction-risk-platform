import yfinance as yf
import pandas as pd
from pathlib import Path
import time

# -----------------------------
# Configuration
# -----------------------------

# 20-stock universe, diversified across 8 S&P 500 sectors — chosen
# deliberately to avoid a single-sector bias (e.g., an all-tech universe
# would make "Momentum" or "Quality" just measure one sector's cycle,
# not a genuine cross-sectional factor).
UNIVERSE = {
    "AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology", "ADBE": "Technology",
    "JPM": "Financials", "BAC": "Financials", "GS": "Financials",
    "JNJ": "Healthcare", "UNH": "Healthcare", "PFE": "Healthcare",
    "AMZN": "Consumer Discretionary", "HD": "Consumer Discretionary", "MCD": "Consumer Discretionary",
    "PG": "Consumer Staples", "KO": "Consumer Staples",
    "XOM": "Energy", "CVX": "Energy",
    "CAT": "Industrials", "HON": "Industrials",
    "GOOGL": "Communication Services", "META": "Communication Services",
}

PRICE_HISTORY_PERIOD = "5y"

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)


# -----------------------------
# Download Price History for Each Ticker
# -----------------------------

def download_all_price_history(tickers, period="5y"):

    all_prices = {}

    for ticker_symbol in tickers:
        print(f"Downloading price history for {ticker_symbol}...")
        try:
            ticker = yf.Ticker(ticker_symbol)
            history = ticker.history(period=period)
            all_prices[ticker_symbol] = history["Close"]
        except Exception as e:
            print(f"  Error downloading {ticker_symbol}: {e}")
        time.sleep(0.3)  # gentle pacing to avoid rate limiting across 20 tickers

    prices_df = pd.DataFrame(all_prices)
    return prices_df


# -----------------------------
# Download Fundamental Data for Each Ticker
# -----------------------------

def download_fundamentals(tickers):

    records = []

    for ticker_symbol in tickers:
        print(f"Downloading fundamentals for {ticker_symbol}...")
        try:
            ticker = yf.Ticker(ticker_symbol)
            info = ticker.info

            records.append({
                "Ticker": ticker_symbol,
                "Sector": UNIVERSE[ticker_symbol],
                "Trailing_PE": info.get("trailingPE"),
                "Price_to_Book": info.get("priceToBook"),
                "Return_on_Equity": info.get("returnOnEquity"),
                "Debt_to_Equity": info.get("debtToEquity"),
                "Profit_Margins": info.get("profitMargins"),
                "Market_Cap": info.get("marketCap"),
            })
        except Exception as e:
            print(f"  Error downloading fundamentals for {ticker_symbol}: {e}")
        time.sleep(0.3)

    fundamentals_df = pd.DataFrame(records)
    return fundamentals_df


# -----------------------------
# Download S&P 500 Benchmark
# -----------------------------

def download_benchmark(period="5y"):
    print("Downloading S&P 500 benchmark...")
    benchmark = yf.Ticker("^GSPC")
    return benchmark.history(period=period)["Close"]


# -----------------------------
# Main
# -----------------------------

if __name__ == "__main__":

    tickers = list(UNIVERSE.keys())

    print(f"Universe: {len(tickers)} stocks across {len(set(UNIVERSE.values()))} sectors\n")

    prices = download_all_price_history(tickers, period=PRICE_HISTORY_PERIOD)
    prices.to_csv(DATA_DIR / "price_history.csv")
    print(f"\nSaved: {DATA_DIR / 'price_history.csv'} ({prices.shape[0]} days x {prices.shape[1]} tickers)")

    fundamentals = download_fundamentals(tickers)
    fundamentals.to_csv(DATA_DIR / "fundamentals.csv", index=False)
    print(f"Saved: {DATA_DIR / 'fundamentals.csv'}")

    benchmark = download_benchmark(period=PRICE_HISTORY_PERIOD)
    benchmark.to_csv(DATA_DIR / "sp500_benchmark.csv")
    print(f"Saved: {DATA_DIR / 'sp500_benchmark.csv'}")

    print("\nDownload completed.")
