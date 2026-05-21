# src/preprocessor.py
# ============================================================
# PREPROCESSOR — Cleans and prepares raw data for ML
# ============================================================
# Raw data is never perfect. This module:
#   1. Removes rows with missing values
#   2. Sorts data by date (oldest to newest)
#   3. Creates our TARGET column (what the model will predict)
#   4. Saves the cleaned data

import pandas as pd
import os
from src.config import DATA_PROCESSED_DIR, TICKER


def clean_data(df):
    """
    Cleans the raw stock data.

    Parameters:
    - df: Raw DataFrame from data_loader.py

    Returns:
    - Cleaned DataFrame
    """

    print("Cleaning data...")

    # Make a copy so we don't accidentally modify the original
    # This is a good habit — always work on a copy
    df = df.copy()

    # Sort rows by Date (oldest first, newest last)
    # This is important because stock data is time-series data —
    # order matters! Tomorrow's price depends on today's.
    df = df.sort_values("Date").reset_index(drop=True)

    # Drop any rows where ANY column has a missing value (NaN)
    # NaN = "Not a Number" — it means the data is missing
    # ML models cannot handle missing values
    rows_before = len(df)
    df = df.dropna()
    rows_after = len(df)

    dropped = rows_before - rows_after
    if dropped > 0:
        print(f"Dropped {dropped} rows with missing values.")

    print(f"Data shape after cleaning: {df.shape}")
    # df.shape returns (number_of_rows, number_of_columns)
    # It's like asking "how big is this table?"

    return df


def create_target_column(df):
    """
    Creates the TARGET column — this is what our ML model will PREDICT.

    Our goal: Predict if tomorrow's price goes UP or DOWN.

    Logic:
    - If tomorrow's closing price > today's closing price → Label = 1 (UP)
    - If tomorrow's closing price <= today's closing price → Label = 0 (DOWN)

    Parameters:
    - df: Cleaned DataFrame

    Returns:
    - DataFrame with a new 'Target' column added
    """

    print("Creating target column...")

    df = df.copy()

    # .shift(-1) moves the 'Close' column UP by 1 row
    # So for each row, 'tomorrow_close' contains the NEXT day's price
    # Example:
    #   Today's Close = 150   |  tomorrow_close = 153  → UP   → Target = 1
    #   Today's Close = 153   |  tomorrow_close = 149  → DOWN → Target = 0
    tomorrow_close = df["Close"].shift(-1)

    # Compare: is tomorrow's price greater than today's?
    # This creates a True/False column
    # We convert True → 1, False → 0 using .astype(int)
    df["Target"] = (tomorrow_close > df["Close"]).astype(int)

    # The LAST row has no "tomorrow" — so its Target will be NaN
    # We drop that row so it doesn't confuse the model
    df = df.dropna(subset=["Target"])

    # Count how many UPs and DOWNs we have
    up_count   = df["Target"].sum()
    down_count = len(df) - up_count
    print(f"Target distribution → UP: {up_count} | DOWN: {down_count}")

    return df


def save_processed_data(df, ticker=TICKER):
    """
    Saves the cleaned, labeled DataFrame to a CSV file.

    Parameters:
    - df:     Processed DataFrame to save
    - ticker: Used to name the file
    """

    filename = os.path.join(DATA_PROCESSED_DIR, f"{ticker}_processed.csv")
    df.to_csv(filename, index=False)
    print(f"Processed data saved to: {filename}")


def load_processed_data(ticker=TICKER):
    """
    Loads previously saved processed data.

    Returns:
    - DataFrame with all features and Target column
    """

    filename = os.path.join(DATA_PROCESSED_DIR, f"{ticker}_processed.csv")

    if not os.path.exists(filename):
        raise FileNotFoundError(
            f"Processed data not found at {filename}. "
            "Run the preprocessing step first."
        )

    df = pd.read_csv(filename, parse_dates=["Date"])
    print(f"Loaded processed data: {df.shape}")
    return df
