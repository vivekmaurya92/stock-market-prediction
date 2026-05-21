# Stock Ticker Symbol Reference

## Quick Cheat Sheet

### Always Works ✅
```bash
python predict.py AAPL   # Apple - US stock, model trained on this
```

### US Stocks (no suffix)
```bash
python predict.py MSFT       # Microsoft
python predict.py GOOGL      # Google
python predict.py TSLA       # Tesla
python predict.py AMZN       # Amazon
python predict.py NVDA       # NVIDIA
python predict.py F          # Ford
python predict.py GM         # General Motors
```

### Indian Stocks (add .NS for NSE)
```bash
python predict.py RELIANCE.NS    # Reliance Industries
python predict.py TCS.NS         # Tata Consultancy Services
python predict.py INFY.NS        # Infosys
python predict.py WIPRO.NS       # Wipro
python predict.py HDFC.NS        # HDFC Bank
python predict.py ICICIBANK.NS   # ICICI Bank
```

### Indian Stocks (add .BO for BSE)
```bash
python predict.py RELIANCE.BO    # Reliance Industries (BSE listing)
python predict.py TCS.BO         # Tata Consultancy Services (BSE)
```

### UK Stocks (add .L for LSE)
```bash
python predict.py BARC.L         # Barclays
python predict.py LLOY.L         # Lloyds Banking Group
python predict.py HSBA.L         # HSBC Holdings
python predict.py BP.L           # BP (British Petroleum)
python predict.py SHELL.L        # Shell
```

### European Stocks
```bash
python predict.py SAP.DE         # SAP (Germany)
python predict.py ASML.AS        # ASML (Netherlands)
python predict.py NOKIA.HE       # Nokia (Finland)
python predict.py LVMH.PA        # LVMH (France)
python predict.py BBVA.MC        # BBVA (Spain)
```

### Canadian Stocks (add .TO for TSE)
```bash
python predict.py RY.TO          # Royal Bank of Canada
python predict.py TD.TO          # Toronto-Dominion Bank
python predict.py BCE.TO         # Bell Canada
python predict.py ENB.TO         # Enbridge
```

### Australian Stocks (add .AX for ASX)
```bash
python predict.py CBA.AX         # Commonwealth Bank
python predict.py BHP.AX         # BHP Group
python predict.py WBC.AX         # Westpac Banking
python predict.py NAB.AX         # National Australia Bank
```

### Japanese Stocks (add .T for TSE)
```bash
python predict.py 6758.T         # Sony
python predict.py 8306.T         # Mitsubishi UFJ Financial
python predict.py 9432.T         # NTT (Nippon Telegraph & Telephone)
```

---

## Multi-Ticker Scans

### US Tech Portfolio
```bash
python predict.py AAPL MSFT GOOGL AMZN NVDA
```

### Indian Blue Chips
```bash
python predict.py RELIANCE.NS TCS.NS INFY.NS WIPRO.NS HDFC.NS
```

### Global Banking
```bash
python predict.py BARC.L HSBA.L RY.TO CBA.AX
```

### Mixed International
```bash
python predict.py AAPL RELIANCE.NS BARC.L SAP.DE CBA.AX
```

---

## With Custom Confidence Threshold

### Stricter (fewer, higher-quality signals)
```bash
python predict.py AAPL 0.65      # 65% confidence required
python predict.py RELIANCE.NS 0.70
```

### Looser (more signals, including weak ones)
```bash
python predict.py AAPL 0.50      # 50% confidence required
```

### Default (recommended balance)
```bash
python predict.py AAPL           # Uses 0.55 threshold
python predict.py AAPL 0.55
```

---

## Exchange Code Reference

| Country | Exchange | Code | Suffix | Example |
|---------|----------|------|--------|---------|
| USA | NASDAQ/NYSE | - | (none) | AAPL |
| India | NSE | NSE | .NS | RELIANCE.NS |
| India | BSE | BSE | .BO | RELIANCE.BO |
| UK | LSE | LSE | .L | BARC.L |
| Germany | Xetra | Xetra | .DE | SAP.DE |
| Netherlands | Euronext | AMS | .AS | ASML.AS |
| Finland | Nasdaq Helsinki | HE | .HE | NOKIA.HE |
| France | Euronext | PAR | .PA | LVMH.PA |
| Spain | Bolsa de Madrid | MC | .MC | BBVA.MC |
| Canada | TSE | TSE | .TO | RY.TO |
| Australia | ASX | ASX | .AX | CBA.AX |
| Japan | TSE | TYO | .T | 6758.T |

---

## How to Find Correct Ticker

### Method 1: Yahoo Finance
1. Go to finance.yahoo.com
2. Search company name
3. Copy the exact ticker symbol
4. Example: "Apple Inc" → **AAPL**

### Method 2: Google Finance
1. Go to google.com/finance
2. Search company name
3. Symbol appears in parentheses
4. Example: "Reliance Industries (NSE: **RELIANCE**)" → RELIANCE.NS

### Method 3: Official Exchange
- **US**: nasdaq.com, nyse.com
- **India NSE**: nseindia.com
- **India BSE**: bseindia.com
- **UK LSE**: londonstockexchange.com
- **Australia ASX**: asx.com.au
- **Canada TSE**: tsx.com
- **Japan**: jpx.co.jp

### Method 4: Command-Line Test
```bash
python predict.py [TICKER]
```
- If it works → ticker is correct ✓
- If it errors → check spelling or add suffix

---

## Troubleshooting

### Error: "No data found for ticker 'RELIANCE'"
**Problem**: Missing exchange suffix
**Solution**: Use `python predict.py RELIANCE.NS` instead

### Error: "No timezone found, symbol may be delisted"
**Problem**: Ticker doesn't exist or is incorrect
**Solution**: 
1. Verify on Yahoo Finance
2. Check spelling
3. Add correct suffix

### Error: "Connection refused"
**Problem**: Network issue or yfinance API temporarily down
**Solution**: System automatically uses sample data, predictions still work

### Error: "Not enough data for backtest"
**Problem**: Ticker has insufficient historical data
**Solution**: Try different ticker or increase download window

---

## Tips & Best Practices

✅ **DO**:
- Start with AAPL to verify setup works
- Check ticker on Yahoo Finance first
- Test multiple tickers to find reliable ones
- Use in paper trading first
- Combine with other analysis

❌ **DON'T**:
- Use obscure/illiquid tickers (poor data)
- Trade based solely on this model
- Ignore current market conditions
- Skip due diligence on fundamentals
- Trade with real money without validation

---

## View Full Ticker Guide

For more details about ticker symbols, exchanges, and troubleshooting:

```bash
python TICKER_GUIDE.py
```

Or check the documentation:
- `notebooks/07_usage_guide.ipynb` — Full usage examples
- `predict.py --help` — (coming soon) Interactive help
- `TICKER_GUIDE.py` — Comprehensive reference
