# src/config.py
# ============================================================
# CONFIGURATION FILE — Central settings for the entire project
# ============================================================
# Think of this like the "settings page" of your project.
# Instead of hardcoding values everywhere, we define them once here
# and import them wherever needed. This is a professional best practice.

import os

# ── Project paths ──────────────────────────────────────────
# os.path.dirname(__file__) gives us the folder where THIS file lives (src/)
# os.path.join() builds a full path by joining folder names correctly
# '..' means "go up one folder level"

# The root folder of the entire project
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Where raw downloaded data will be saved
DATA_RAW_DIR = os.path.join(BASE_DIR, "data", "raw")

# Where cleaned/processed data will be saved
DATA_PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")

# Where trained models will be saved
MODELS_DIR = os.path.join(BASE_DIR, "models")

# ── Stock settings ─────────────────────────────────────────
# This is the stock we will predict. "AAPL" = Apple Inc.
# You can change this to any valid stock ticker symbol.
# Examples: "TSLA" (Tesla), "GOOGL" (Google), "MSFT" (Microsoft)
TICKER = "AAPL"

# Date range for downloading historical data
# We use 5 years of data so our model has enough to learn from
START_DATE = "2019-01-01"
END_DATE   = "2024-01-01"

# ── Machine learning settings ──────────────────────────────
# What fraction of data is used for testing (20% = 0.2)
# The remaining 80% is used to train the model
TEST_SIZE = 0.2

# Random state ensures results are reproducible
# (same number = same random splits every time you run the code)
RANDOM_STATE = 42

# ── Feature engineering settings ───────────────────────────
# These numbers define how many past days to look at
# when calculating moving averages and other indicators
MA_SHORT = 10   # Short moving average window (10 days)
MA_LONG  = 50   # Long moving average window (50 days)
RSI_PERIOD = 14 # Standard RSI calculation period
