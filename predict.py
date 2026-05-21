#!/usr/bin/env python
"""
predict.py — Command-line prediction tool
============================================================

Quick Start:
  python predict.py                    ← uses default ticker (AAPL)
  python predict.py TSLA               ← predict Tesla
  python predict.py MSFT 0.60          ← predict MSFT with 60% threshold
  python predict.py GOOGL AMZN NVDA    ← scan multiple tickers

TICKER SYMBOLS (with examples):
  
  US Stocks (no suffix needed):
    python predict.py AAPL              ✓ Apple Inc
    python predict.py MSFT              ✓ Microsoft
    python predict.py TSLA              ✓ Tesla
    python predict.py GOOGL AMZN NVDA   ✓ Multi-ticker scan
  
  Indian Stocks (NSE - use .NS suffix):
    python predict.py RELIANCE.NS       ✓ Reliance Industries
    python predict.py TCS.NS            ✓ Tata Consultancy Services
    python predict.py INFY.NS           ✓ Infosys
    python predict.py RELIANCE.NS TCS.NS INFY.NS   ✓ Multi-ticker
  
  UK Stocks (LSE - use .L suffix):
    python predict.py BARC.L            ✓ Barclays
    python predict.py LLOY.L            ✓ Lloyds Banking Group
  
  Other Markets:
    python predict.py SAP.DE            ✓ SAP (Germany)
    python predict.py ASML.AS           ✓ ASML (Netherlands)
    python predict.py RY.TO             ✓ Royal Bank (Canada)
    python predict.py CBA.AX            ✓ Commonwealth Bank (Australia)

With Custom Threshold:
  python predict.py AAPL 0.55          ← 55% confidence (default)
  python predict.py AAPL 0.60          ← 60% confidence (stricter)
  python predict.py AAPL 0.65          ← 65% confidence (very strict)

For ticker symbol help:
  python TICKER_GUIDE.py               ← Show complete ticker reference
  
Full documentation:
  See notebooks/07_usage_guide.ipynb for detailed examples
  See TICKER_GUIDE.py for international stock symbols
"""

import sys
import os

# Add project root to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.predictor import predict_ticker, compare_tickers
from src.config    import TICKER


def main():
    args = sys.argv[1:]   # Everything after "python predict.py"

    if not args:
        # No arguments → predict the default ticker
        predict_ticker(ticker=TICKER, threshold=0.55, verbose=True)

    elif len(args) == 1:
        ticker = args[0].upper()

        # Check if it's a threshold number or a ticker
        try:
            threshold = float(ticker)
            # It's a number — use default ticker with this threshold
            predict_ticker(ticker=TICKER,
                           threshold=threshold, verbose=True)
        except ValueError:
            # It's a ticker string
            predict_ticker(ticker=ticker,
                           threshold=0.55, verbose=True)

    elif len(args) == 2:
        # Could be: "TSLA 0.60" (ticker + threshold)
        # or: "AAPL MSFT" (two tickers)
        try:
            threshold = float(args[1])
            # Second arg is a number → ticker + threshold
            predict_ticker(ticker=args[0].upper(),
                           threshold=threshold, verbose=True)
        except ValueError:
            # Both are tickers → multi-scan
            compare_tickers([a.upper() for a in args], threshold=0.55)

    else:
        # Multiple tickers → scan all of them
        tickers = [a.upper() for a in args]
        compare_tickers(tickers, threshold=0.55)


if __name__ == "__main__":
    main()
