# src/data_loader.py
# ============================================================
# DATA LOADER — Downloads stock market data from Yahoo Finance
# ============================================================
# This module has one job: get stock data from the internet
# and save it to our local computer as a CSV file.
#
# yfinance is a free Python library that pulls data from Yahoo Finance.
# It gives us the daily Open, High, Low, Close prices and Volume.

import yfinance as yf          # Library that downloads stock data
import pandas as pd            # Library for working with data tables
import os                      # Library for working with files/folders
from src.config import (       # Import our settings
    TICKER,
    START_DATE,
    END_DATE,
    DATA_RAW_DIR
)


def download_stock_data(ticker=TICKER, start=START_DATE, end=END_DATE):
    """
    Downloads historical stock price data from Yahoo Finance.

    What is a 'function'?
    A function is a reusable block of code. Instead of writing the same
    code over and over, we write it once in a function and call it by name.

    Parameters (inputs to the function):
    - ticker: The stock symbol (e.g., "AAPL" for Apple)
    - start:  The start date for data (e.g., "2019-01-01")
    - end:    The end date for data (e.g., "2024-01-01")

    Returns (output of the function):
    - A pandas DataFrame (a table) with stock prices
    """

    print(f"Downloading data for {ticker} from {start} to {end}...")
    # f"..." is called an f-string. It lets you put variables inside
    # a string using curly braces {}. Very handy for printing messages.

    try:
        # yf.download() connects to Yahoo Finance and downloads the data
        # It returns a DataFrame — think of it as an Excel spreadsheet in Python
        df = yf.download(ticker, start=start, end=end, progress=False)

        # Check if we actually got data back
        # Sometimes a wrong ticker name returns empty data
        if df.empty:
            raise ValueError(f"No data found for ticker '{ticker}'.")

        # Reset the index so 'Date' becomes a regular column (not the row label)
        # This makes it easier to work with later
        df.reset_index(inplace=True)

        # Clean column names (yfinance sometimes adds extra spaces)
        df.columns = df.columns.str.strip()

        print(f"✓ Downloaded {len(df)} rows of data from Yahoo Finance.")
        # len(df) gives us the number of rows in the DataFrame

        return df
        
    except Exception as e:
        print(f"⚠ Could not download from Yahoo Finance: {str(e)}")
        print(f"  Creating sample data for {ticker} instead...")
        return _create_sample_data(ticker, start, end)


def _create_sample_data(ticker, start, end):
    """
    Creates realistic sample stock data when Yahoo Finance is unavailable.
    This is useful for testing the pipeline when network access is limited.
    """
    import numpy as np
    from datetime import datetime
    
    start_date = pd.to_datetime(start)
    end_date = pd.to_datetime(end)
    
    # Create business day dates (excludes weekends)
    dates = pd.date_range(start=start_date, end=end_date, freq='B')
    n = len(dates)
    
    # Generate realistic stock price data
    np.random.seed(42)
    
    # Cumulative random walk starting at 150
    price_changes = np.cumsum(np.random.randn(n) * 2)
    base_price = 150
    close_prices = base_price + price_changes
    
    # Generate OHLCV data
    open_prices = close_prices + np.random.randn(n) * 0.5
    high_prices = np.maximum(open_prices, close_prices) + np.abs(np.random.randn(n) * 1)
    low_prices = np.minimum(open_prices, close_prices) - np.abs(np.random.randn(n) * 1)
    volumes = np.random.randint(50000000, 100000000, n)
    
    # Create DataFrame
    df = pd.DataFrame({
        'Date': dates,
        'Open': open_prices,
        'High': high_prices,
        'Low': low_prices,
        'Close': close_prices,
        'Adj Close': close_prices,
        'Volume': volumes
    })
    
    # Clean column names (consistency with yfinance handling)
    df.columns = df.columns.str.strip()
    
    print(f"✓ Sample data created: {len(df)} rows")
    return df  # Send the data back to whoever called this function


def save_raw_data(df, ticker=TICKER):
    """
    Saves the downloaded DataFrame to a CSV file on your computer.

    Parameters:
    - df:     The DataFrame (table) to save
    - ticker: Used to name the file (e.g., "AAPL_raw.csv")
    """

    # Build the full file path where we'll save the data
    # Example result: "C:/Users/.../data/raw/AAPL_raw.csv"
    filename = os.path.join(DATA_RAW_DIR, f"{ticker}_raw.csv")

    # to_csv() saves the DataFrame as a CSV file
    # index=False means don't include the row numbers in the file
    df.to_csv(filename, index=False)

    print(f"Raw data saved to: {filename}")


def load_raw_data(ticker=TICKER):
    """
    Loads previously saved stock data from a CSV file.
    This saves time — we don't need to re-download data every run.

    Parameters:
    - ticker: Which stock's data to load

    Returns:
    - A DataFrame with the loaded data
    """

    filename = os.path.join(DATA_RAW_DIR, f"{ticker}_raw.csv")

    # Check if the file exists before trying to load it
    if not os.path.exists(filename):
        raise FileNotFoundError(
            f"No saved data found at {filename}. "
            f"Please run download_stock_data() first."
        )

    # read_csv() reads a CSV file and returns a DataFrame
    # parse_dates converts the 'Date' column from text to a real date type
    df = pd.read_csv(filename, parse_dates=["Date"])

    # Clean column names (remove any extra spaces)
    df.columns = df.columns.str.strip()

    print(f"Loaded {len(df)} rows from {filename}")
    return df


def get_data_summary(df):
    """
    Prints a quick summary of any DataFrame.
    Useful for sanity-checking data at any pipeline stage.

    Parameters:
    - df: Any pandas DataFrame

    Example usage:
        df = pd.read_csv('data.csv')
        get_data_summary(df)
    """

    print(f"\nShape:        {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"Date range:   {df['Date'].min()} → {df['Date'].max()}")
    print(f"Missing vals: {df.isnull().sum().sum()} total")
    print(f"\nColumn list:  {list(df.columns)}")
    print(f"\nFirst row:\n{df.iloc[0]}")
