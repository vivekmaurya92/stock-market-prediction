# src/feature_engineering.py
# ============================================================
# FEATURE ENGINEERING — Creates new columns that help the ML model
# ============================================================
# Raw prices alone don't tell the model much.
# We calculate technical indicators that traders use every day —
# things like moving averages, RSI, and daily returns.
# Each new column is called a "feature".

import pandas as pd
import numpy as np
from src.config import MA_SHORT, MA_LONG, RSI_PERIOD


def add_moving_averages(df):
    """
    Adds short and long moving averages.

    What is a moving average?
    Average of the last N days' closing prices.
    Example (10-day MA): Average of the past 10 days.
    When the short MA crosses above the long MA → bullish signal (price going up).
    When the short MA crosses below the long MA → bearish signal (price going down).

    Parameters:
    - df: DataFrame with at least a 'Close' column

    Returns:
    - DataFrame with new MA columns added
    """

    df = df.copy()

    # .rolling(window=10) looks at a sliding window of 10 rows
    # .mean() calculates the average of those rows
    df[f"MA_{MA_SHORT}"]  = df["Close"].rolling(window=MA_SHORT).mean()
    df[f"MA_{MA_LONG}"]   = df["Close"].rolling(window=MA_LONG).mean()

    # MA_ratio: How does the short trend compare to the long trend?
    # If ratio > 1: short-term average is higher → upward momentum
    # If ratio < 1: short-term average is lower → downward momentum
    df["MA_ratio"] = df[f"MA_{MA_SHORT}"] / df[f"MA_{MA_LONG}"]

    return df


def add_daily_return(df):
    """
    Adds the daily percentage return.

    What is daily return?
    How much did the stock price change today vs yesterday?
    Formula: (today's price - yesterday's price) / yesterday's price × 100

    A positive return means price went up today.
    A negative return means price went down today.
    """

    df = df.copy()

    # .pct_change() calculates percentage change from the previous row
    # Multiply by 100 to get a percentage (e.g., 0.02 → 2%)
    df["Daily_Return"] = df["Close"].pct_change() * 100

    return df


def add_volatility(df):
    """
    Adds rolling volatility (standard deviation of daily returns).

    What is volatility?
    How much does the stock price jump around?
    High volatility = unpredictable, risky stock.
    Low volatility = stable, predictable stock.

    We measure it using standard deviation of returns over 10 days.
    """

    df = df.copy()

    # .rolling(window=10).std() = standard deviation over last 10 days
    # Standard deviation measures "spread" — how far values stray from average
    df["Volatility_10"] = df["Daily_Return"].rolling(window=10).std()

    return df


def add_rsi(df):
    """
    Adds the RSI (Relative Strength Index) — a momentum indicator.

    What is RSI?
    RSI measures if a stock is "overbought" or "oversold":
    - RSI > 70 → overbought (price rose too fast, may drop soon)
    - RSI < 30 → oversold (price fell too fast, may rise soon)
    - RSI between 30–70 → normal zone

    RSI is calculated over 14 days (standard in trading).
    """

    df = df.copy()

    # Calculate daily price changes
    delta = df["Close"].diff()  # diff() = today's price minus yesterday's price

    # Separate gains (positive changes) and losses (negative changes)
    gain = delta.clip(lower=0)          # Keep only positive values (gains)
    loss = (-delta).clip(lower=0)       # Keep only positive loss values

    # Calculate average gain and average loss over RSI_PERIOD (14 days)
    avg_gain = gain.rolling(window=RSI_PERIOD).mean()
    avg_loss = loss.rolling(window=RSI_PERIOD).mean()

    # RS = Relative Strength = avg_gain / avg_loss
    rs = avg_gain / avg_loss

    # RSI formula: 100 - (100 / (1 + RS))
    df["RSI"] = 100 - (100 / (1 + rs))

    return df


def add_volume_ratio(df):
    """
    Adds a volume ratio feature.

    What is volume ratio?
    Compares today's trading volume to the 20-day average volume.
    High volume on an up day = strong bullish signal.
    High volume on a down day = strong bearish signal.
    """

    df = df.copy()

    avg_volume = df["Volume"].rolling(window=20).mean()
    df["Volume_Ratio"] = df["Volume"] / avg_volume

    return df


def build_features(df):
    """
    Master function — runs ALL feature engineering steps in order.

    Call this one function instead of calling each one separately.
    It builds all features and drops rows with NaN values (which appear
    at the start of the data while rolling windows are still "warming up").

    Parameters:
    - df: Cleaned DataFrame with a Target column

    Returns:
    - DataFrame with ALL features added, NaNs removed
    """

    print("Building features...")

    df = add_moving_averages(df)
    df = add_daily_return(df)
    df = add_volatility(df)
    df = add_rsi(df)
    df = add_volume_ratio(df)

    # Drop rows with NaN — they appear at the start because rolling windows
    # need at least N rows before they can calculate (e.g., 50-day MA needs
    # the first 50 rows before it gives a valid result)
    rows_before = len(df)
    df = df.dropna()
    rows_after = len(df)
    print(f"Dropped {rows_before - rows_after} rows due to NaN (from rolling windows)")

    print(f"Feature engineering complete. Final shape: {df.shape}")
    print(f"Features created: {list(df.columns)}")

    return df


# Define which columns are FEATURES (inputs to the model)
# We deliberately exclude 'Date', 'Target', and raw OHLCV columns
# because the model should learn from derived indicators, not raw prices
FEATURE_COLUMNS = [
    "MA_10", "MA_50", "MA_ratio",
    "Daily_Return", "Volatility_10",
    "RSI", "Volume_Ratio"
]
