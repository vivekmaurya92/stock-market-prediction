#!/usr/bin/env python
"""
Stock Ticker Symbol Guide
==========================

This document explains how to use different stock tickers with the prediction system.

KEY POINTS:
- The model is trained on AAPL (Apple) data
- You can predict ANY ticker, but quality depends on market conditions
- Some exchanges require special suffixes

TICKER FORMAT BY REGION
=======================

UNITED STATES (US)
  Format: SYMBOL
  Examples:
    • AAPL    (Apple)
    • MSFT    (Microsoft)
    • GOOGL   (Google)
    • TSLA    (Tesla)
    • AMZN    (Amazon)
    • NVDA    (NVIDIA)
  
  No suffix needed!

INDIA (NSE - National Stock Exchange)
  Format: SYMBOL.NS
  Examples:
    • RELIANCE.NS  (Reliance Industries)
    • TCS.NS       (Tata Consultancy Services)
    • INFY.NS      (Infosys)
    • WIPRO.NS     (Wipro)
    • HDFC.NS      (HDFC Bank)
  
  Use .NS suffix for NSE stocks

INDIA (BSE - Bombay Stock Exchange)
  Format: SYMBOL.BO
  Examples:
    • RELIANCE.BO  (Reliance Industries)
    • TCS.BO       (Tata Consultancy Services)
  
  Use .BO suffix for BSE stocks

UNITED KINGDOM (LSE - London Stock Exchange)
  Format: SYMBOL.L
  Examples:
    • BARC.L   (Barclays)
    • LLOY.L   (Lloyds Banking Group)
    • HSBA.L   (HSBC Holdings)
    • BP.L     (BP)
    • SHELL.L  (Shell)
  
  Use .L suffix for LSE stocks

EUROPE (Various Exchanges)
  Format: SYMBOL.{EXCHANGE_CODE}
  Examples:
    • SAP.DE       (SAP - Germany)
    • ASML.AS      (ASML - Netherlands)
    • NOKIA.HE     (Nokia - Finland)
    • LVMH.PA      (LVMH - France)

CANADA (TSE - Toronto Stock Exchange)
  Format: SYMBOL.TO
  Examples:
    • RY.TO        (Royal Bank of Canada)
    • TD.TO        (Toronto-Dominion Bank)
    • BCE.TO       (Bell Canada)

AUSTRALIA (ASX - Australian Securities Exchange)
  Format: SYMBOL.AX
  Examples:
    • CBA.AX       (Commonwealth Bank)
    • BHP.AX       (BHP Group)
    • WBC.AX       (Westpac Banking)

JAPAN (TSE - Tokyo Stock Exchange)
  Format: SYMBOL.T
  Examples:
    • 6758.T       (Sony)
    • 8306.T       (Mitsubishi UFJ Financial)
    • 9432.T       (Nippon Telegraph & Telephone)


QUICK REFERENCE TABLE
====================

Region          Format          Suffix   Examples
────────────────────────────────────────────────────────────
USA             SYMBOL          (none)   AAPL, MSFT, GOOGL
India (NSE)     SYMBOL.NS       .NS      RELIANCE.NS, TCS.NS
India (BSE)     SYMBOL.BO       .BO      RELIANCE.BO
UK (LSE)        SYMBOL.L        .L       BARC.L, LLOY.L
Europe          SYMBOL.XX       (varies) SAP.DE, ASML.AS
Canada (TSE)    SYMBOL.TO       .TO      RY.TO, BCE.TO
Australia (ASX) SYMBOL.AX       .AX      CBA.AX, BHP.AX
Japan (TSE)     SYMBOL.T        .T       6758.T, 9432.T


COMMAND-LINE EXAMPLES
=====================

# Always works (trained on US data)
python predict.py AAPL

# Other US stocks
python predict.py TSLA
python predict.py MSFT
python predict.py GOOGL AMZN NVDA

# Indian stocks (NSE)
python predict.py RELIANCE.NS
python predict.py TCS.NS
python predict.py RELIANCE.NS TCS.NS INFY.NS

# UK stocks (LSE)
python predict.py BARC.L
python predict.py LLOY.L

# Mixed portfolio
python predict.py AAPL RELIANCE.NS BARC.L

# With custom threshold
python predict.py AAPL 0.65
python predict.py RELIANCE.NS 0.60


IMPORTANT NOTES
===============

1. MODEL GENERALIZATION
   • Model is trained on AAPL (Apple) US stock data
   • Works better on liquid, US-listed stocks
   • May be less accurate on:
     - Illiquid stocks (low volume)
     - Different market conditions
     - Stocks with different volatility profiles

2. DATA AVAILABILITY
   • yfinance must support the ticker symbol
   • If symbol fails, system falls back to sample data
   • Some delisted or defunct symbols will error

3. MARKET HOURS
   • Use .NS for after-hours Indian data
   • Use .L for London market hours
   • Timing affects data freshness

4. QUALITY VARIES BY TICKER
   • Accuracy depends on:
     - Feature quality (MA, RSI, Volatility)
     - Liquidity (higher = more predictable)
     - Market regime (trending vs choppy)
   • Always validate with recent backtests

5. EXCHANGE SYMBOLS REFERENCE
   US          (no suffix)
   NSE India   .NS
   BSE India   .BO
   London      .L
   Germany     .DE
   Netherlands .AS
   Finland     .HE
   France      .PA
   Canada      .TO
   Australia   .AX
   Japan       .T


HOW TO FIND THE CORRECT TICKER
===============================

1. Yahoo Finance: finance.yahoo.com
   • Search the company name
   • Copy exact symbol (includes suffix)
   • Example: "Apple Inc" → AAPL

2. Google Finance: google.com/finance
   • Search company name
   • Note the ticker in parentheses
   • Example: "Reliance Industries (NSE: RELIANCE)"

3. Official Exchange Websites
   • NSE: www.nseindia.com
   • LSE: www.londonstockexchange.com
   • ASX: www.asx.com.au

4. Command-Line Test
   python predict.py [TICKER]
   • If it works → ticker is correct
   • If it fails → check suffix or symbol spelling


TROUBLESHOOTING
===============

ERROR: "No data found for ticker 'RELIANCE'"
SOLUTION: Add suffix → RELIANCE.NS

ERROR: "No timezone found, symbol may be delisted"
CAUSE: Ticker doesn't exist or is incorrect
SOLUTION: Verify on Yahoo Finance or Google Finance

ERROR: "Connection refused"
CAUSE: Network issue or yfinance API down
SOLUTION: Use local sample data (system falls back automatically)

ERROR: "Not enough data"
CAUSE: Ticker has insufficient historical data
SOLUTION: Try increasing download window (days=180 instead of 120)


BEST PRACTICES
==============

1. Start with AAPL (always works for testing)
2. Verify ticker on Yahoo Finance first
3. Test with: python predict.py [TICKER]
4. Use portfolio scanning for multiple stocks
5. Validate accuracy on recent data first
6. Combine with other analysis (news, fundamentals)
7. Use in paper trading before real money

"""

if __name__ == "__main__":
    print(__doc__)
