#!/usr/bin/env python
"""
Phase 8: Production Prediction System
======================================
Run from the project root with:
    python notebooks/06_prediction_system.py
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.predictor import predict_ticker, compare_tickers, backtest_recent
from src.config    import TICKER


# ── Demo 1: Single ticker prediction ─────────────────────────
print("\n" + "=" * 52)
print("  DEMO 1: Single Ticker Prediction")
print("=" * 52)

result = predict_ticker(
    ticker    = TICKER,
    threshold = 0.55,   # require 55% confidence for a strong signal
    verbose   = True    # print the full report
)

# The result dict can be used programmatically
print("\nProgrammatic result dictionary:")
for k, v in result.items():
    if k != 'features':
        print(f"  {k:<20} {v}")


# ── Demo 2: Multi-ticker scan ─────────────────────────────────
print("\n" + "=" * 52)
print("  DEMO 2: Multi-Ticker Scan")
print("=" * 52)

# Watch all major tech stocks in one scan
watchlist = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA']
all_results = compare_tickers(watchlist, threshold=0.55)


# ── Demo 3: Recent backtest ───────────────────────────────────
print("\n" + "=" * 52)
print("  DEMO 3: Recent Backtest (last 30 days)")
print("=" * 52)

backtest = backtest_recent(ticker=TICKER, days_back=30)
if backtest:
    print(f"\n  Backtest accuracy: {backtest['accuracy']*100:.1f}%")
