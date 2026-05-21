# notebooks/01_download_and_explore.py
# ============================================================
# PHASE 3 — Download, inspect, and understand stock data
# ============================================================
# Run this file from the terminal with:
#   python notebooks/01_download_and_explore.py
#
# What this script does:
#   1. Downloads 5 years of Apple stock data from Yahoo Finance
#   2. Saves it to data/raw/AAPL_raw.csv
#   3. Prints a complete exploration of the data so you understand
#      exactly what you're working with before building the ML model

import sys
import os

# Add the project root to Python's path so we can import from src/
# Without this line, Python won't know where to find our src/ folder
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Import our own modules from src/
from src.data_loader import download_stock_data, save_raw_data
from src.config import TICKER, START_DATE, END_DATE, DATA_RAW_DIR


# ── SECTION 1: Download the data ─────────────────────────────────────────────

print("=" * 60)
print("  PHASE 3 — Stock Data Download & Exploration")
print("=" * 60)

# Call our download function from src/data_loader.py
# This connects to Yahoo Finance and downloads the data
df = download_stock_data(ticker=TICKER, start=START_DATE, end=END_DATE)

# Save the raw data to data/raw/AAPL_raw.csv
save_raw_data(df, ticker=TICKER)


# ── SECTION 2: Basic data inspection ─────────────────────────────────────────
# Before doing any ML, always explore your data.
# This is called "sanity checking" — making sure the data makes sense.

print("\n" + "=" * 60)
print("  SECTION 1: Basic Info")
print("=" * 60)

print(f"\nTicker:     {TICKER}")
print(f"Date range: {START_DATE}  →  {END_DATE}")
print(f"Total rows: {len(df)}")
# Each row = one trading day. Markets close on weekends and holidays,
# so 5 years of data = roughly 1,260 trading days (not 1,825)

print(f"\nColumn names: {list(df.columns)}")
# Expected columns: Date, Open, High, Low, Close, Adj Close, Volume


# ── SECTION 3: Show the first and last few rows ───────────────────────────────

print("\n" + "=" * 60)
print("  SECTION 2: First 5 Rows (oldest data)")
print("=" * 60)
# .head(5) shows the first 5 rows
# pd.set_option makes columns wide enough to read properly
pd.set_option('display.max_columns', 10)
pd.set_option('display.width', 120)
pd.set_option('display.float_format', '{:.2f}'.format)
print(df.head(5).to_string(index=False))

print("\n" + "=" * 60)
print("  SECTION 3: Last 5 Rows (most recent data)")
print("=" * 60)
# .tail(5) shows the last 5 rows — the most recent trading days
print(df.tail(5).to_string(index=False))


# ── SECTION 4: Data types and missing values ─────────────────────────────────

print("\n" + "=" * 60)
print("  SECTION 4: Data Types & Missing Values")
print("=" * 60)
# .dtypes shows what type each column is
# float64 = decimal number, int64 = whole number, object = text/date
print("\nColumn data types:")
print(df.dtypes)

# Check for missing values in every column
# Missing values are dangerous — ML models can't handle them
missing = df.isnull().sum()
print(f"\nMissing values per column:")
print(missing)

if missing.sum() == 0:
    print("\nGreat news: No missing values found!")
else:
    print(f"\nWarning: {missing.sum()} total missing values found. We'll handle these in preprocessing.")


# ── SECTION 5: Statistical summary ───────────────────────────────────────────

print("\n" + "=" * 60)
print("  SECTION 5: Statistical Summary")
print("=" * 60)
# .describe() calculates key statistics for every numeric column:
#   count  = how many non-null values
#   mean   = average
#   std    = standard deviation (how spread out the values are)
#   min    = smallest value
#   25%    = 25th percentile (25% of values are below this)
#   50%    = median (middle value)
#   75%    = 75th percentile
#   max    = largest value
print(df.describe().round(2).to_string())


# ── SECTION 6: Understanding key price metrics ────────────────────────────────

print("\n" + "=" * 60)
print("  SECTION 6: Key Insights from the Data")
print("=" * 60)

# The 'Close' column is our most important column
close_prices = df['Close']

print(f"\nApple stock price analysis ({START_DATE} to {END_DATE}):")
print(f"  Lowest close price:   ${close_prices.min():.2f}")
print(f"  Highest close price:  ${close_prices.max():.2f}")
print(f"  Average close price:  ${close_prices.mean():.2f}")
print(f"  Price change overall: ${(close_prices.iloc[-1] - close_prices.iloc[0]):.2f}")

# Calculate overall return over 5 years
start_price = close_prices.iloc[0]   # .iloc[0] = first row
end_price   = close_prices.iloc[-1]  # .iloc[-1] = last row
total_return = ((end_price - start_price) / start_price) * 100
print(f"  Total 5-year return:  {total_return:.1f}%")

# Daily price range (High - Low) tells us how volatile each day is
df['Daily_Range'] = df['High'] - df['Low']
print(f"\nAverage daily price range (High - Low): ${df['Daily_Range'].mean():.2f}")
print(f"Biggest single-day swing:               ${df['Daily_Range'].max():.2f}")

# Volume analysis
print(f"\nAverage daily volume:   {df['Volume'].mean():,.0f} shares")
print(f"Highest volume day:     {df['Volume'].max():,.0f} shares")
print(f"Lowest volume day:      {df['Volume'].min():,.0f} shares")
# :,.0f formats large numbers with commas (e.g. 80,000,000)


# ── SECTION 7: Check up/down balance ─────────────────────────────────────────

print("\n" + "=" * 60)
print("  SECTION 7: How Often Does Apple Go Up vs Down?")
print("=" * 60)

# Calculate daily change direction
# If today's close > yesterday's close → UP day
# Otherwise → DOWN day
df['Direction'] = (df['Close'] > df['Close'].shift(1))
# shift(1) moves the column DOWN by 1 row — so for each row,
# shift(1) gives us yesterday's close price

up_days   = df['Direction'].sum()
down_days = len(df) - up_days - 1  # -1 for the first row (no yesterday)
total_days = up_days + down_days

print(f"\nUp days:   {up_days} ({up_days/total_days*100:.1f}%)")
print(f"Down days: {down_days} ({down_days/total_days*100:.1f}%)")

# This is important for ML!
# If data is perfectly balanced (50/50), the model has a fair challenge.
# If 70% of days are UP, a dumb model that always says UP would be 70% accurate!
# We need to keep this balance in mind.


# ── SECTION 8: Data analysis complete ──────────────────────────────────

print("\n" + "=" * 60)
print("  PHASE 3 COMPLETE!")
print(f"  Raw data saved:   data/raw/{TICKER}_raw.csv")
print("  You are ready for the ML Pipeline (main.py)")
print("=" * 60)
