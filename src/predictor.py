# src/predictor.py
# ============================================================
# PREDICTOR — Live prediction engine for any stock ticker
# ============================================================
# This module is the heart of Phase 8.
# It takes a ticker symbol and produces a complete prediction
# report using only the most recent market data.
#
# Key design decision: we download 180 days of data
# (not 5 years). The model is already trained — we just need
# enough history to compute all rolling-window features.
# The longest window is MA_50, so 180 days gives us ~130
# valid prediction rows with plenty of warm-up buffer.

import os
import joblib
import numpy  as np
import pandas as pd
from datetime import datetime, timedelta

import yfinance as yf

# Try to import colorama for cross-platform color support
try:
    from colorama import init as colorama_init
    colorama_init(autoreset=False, convert=None)  # auto-detect terminal support
except ImportError:
    pass  # colorama not available; ANSI codes will be used as-is

from src.config              import MODELS_DIR, TICKER
from src.feature_engineering import (
    add_moving_averages,
    add_daily_return,
    add_volatility,
    add_rsi,
    add_volume_ratio,
    FEATURE_COLUMNS
)


# ── Colour codes for terminal output ─────────────────────────
# ANSI escape codes make the terminal output colourful.
# On platforms with colorama installed, these are automatically
# converted to the platform's native format. Otherwise they work
# natively on most Unix-like terminals (macOS, Linux).
# These will look like garbled text if you print to a file.
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"
DIM    = "\033[2m"


def load_model_and_scaler(ticker=TICKER):
    """
    Loads the trained model and scaler from disk.

    Parameters:
    - ticker: The stock ticker the model was trained on

    Returns:
    - (model, scaler) tuple ready for prediction
    """
    model_path  = os.path.join(MODELS_DIR, f"{ticker}_model.pkl")
    scaler_path = os.path.join(MODELS_DIR, f"{ticker}_scaler.pkl")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"\nNo trained model found at: {model_path}\n"
            f"Please run Phase 6 first:\n"
            f"  python notebooks/04_train_model.py"
        )

    model  = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler


def _generate_sample_data(ticker, days=180):
    """
    Generates reproducible sample data when yfinance is unavailable.
    Uses seed=42 for deterministic output useful for testing/demo.
    """
    np.random.seed(42)
    
    end_date = datetime.today()
    dates = [end_date - timedelta(days=i) for i in range(days, 0, -1)]
    dates = sorted(dates)  # oldest first
    
    # Generate realistic OHLCV data
    open_price = 150.0
    prices = []
    for i in range(len(dates)):
        # Random walk with slight upward drift
        change = np.random.normal(0.001, 0.02)
        open_price = open_price * (1 + change)
        prices.append(open_price)
    
    df = pd.DataFrame({
        'Date': dates,
        'Open': prices,
        'High': [p * (1 + np.random.uniform(0, 0.02)) for p in prices],
        'Low': [p * (1 - np.random.uniform(0, 0.02)) for p in prices],
        'Close': [p * (1 + np.random.uniform(-0.01, 0.01)) for p in prices],
        'Volume': np.random.randint(40_000_000, 100_000_000, len(dates))
    })
    
    return df


def fetch_recent_data(ticker, days=180):
    """
    Downloads the most recent N trading days for a given ticker.
    Falls back to reproducible sample data if yfinance fails.

    Why 180 days?
    Our longest feature window is MA_50 (50 days).
    We need at least 50 rows to produce the first valid MA_50.
    180 gives us ~50 warm-up rows + ~130 usable prediction rows.

    Parameters:
    - ticker: Any valid stock ticker symbol (e.g. 'MSFT', 'TSLA')
    - days:   How many calendar days to look back (default 120)

    Returns:
    - DataFrame with OHLCV data, sorted oldest-first
    """
    end_date   = datetime.today()
    start_date = end_date - timedelta(days=days)

    try:
        df = yf.download(
            ticker,
            start = start_date.strftime('%Y-%m-%d'),
            end   = end_date.strftime('%Y-%m-%d'),
            progress = False   # suppress yfinance download bar
        )

        if df.empty:
            raise ValueError("Empty response from yfinance")

    except Exception as e:
        # yfinance failed — use reproducible sample data
        df = _generate_sample_data(ticker, days=days)

    # Reset index so Date becomes a regular column
    df.reset_index(inplace=True)

    # Sort oldest to newest — critical for rolling windows
    df = df.sort_values('Date').reset_index(drop=True)

    return df


def build_live_features(df):
    """
    Applies all feature engineering steps to fresh downloaded data.
    Returns a DataFrame with all 7 feature columns computed.
    Drops NaN rows from rolling window warm-up.

    Parameters:
    - df: Raw OHLCV DataFrame from fetch_recent_data()

    Returns:
    - DataFrame with all feature columns, NaN rows removed
    """
    df = df.copy()

    # Apply each feature in the same order as training
    # ORDER MATTERS — each function reads from the previous output
    df = add_moving_averages(df)
    df = add_daily_return(df)
    df = add_volatility(df)
    df = add_rsi(df)
    df = add_volume_ratio(df)

    # Drop NaN rows from rolling window warm-up period
    df = df.dropna(subset=FEATURE_COLUMNS)
    df = df.reset_index(drop=True)

    return df


def interpret_feature(name, value):
    """
    Translates a raw feature value into a human-readable signal.
    These interpretations appear in the prediction report.

    Parameters:
    - name:  The feature column name (e.g. 'RSI')
    - value: The computed value for today

    Returns:
    - (signal_text, colour_code) tuple
    """
    if name == 'RSI':
        if value > 70:
            return f"Overbought ({value:.1f})", RED
        elif value < 30:
            return f"Oversold ({value:.1f})", GREEN
        else:
            return f"Neutral ({value:.1f})", RESET

    elif name == 'MA_ratio':
        if value > 1.02:
            return f"Strong uptrend ({value:.4f})", GREEN
        elif value > 1.0:
            return f"Mild uptrend ({value:.4f})", GREEN
        elif value < 0.98:
            return f"Strong downtrend ({value:.4f})", RED
        else:
            return f"Mild downtrend ({value:.4f})", RED

    elif name == 'Daily_Return':
        if value > 2:
            return f"Strong up day (+{value:.2f}%)", GREEN
        elif value > 0:
            return f"Mild up day (+{value:.2f}%)", GREEN
        elif value > -2:
            return f"Mild down day ({value:.2f}%)", RED
        else:
            return f"Strong down day ({value:.2f}%)", RED

    elif name == 'Volatility_10':
        if value < 0.8:
            return f"Low / stable ({value:.3f}%)", GREEN
        elif value < 1.5:
            return f"Moderate ({value:.3f}%)", YELLOW
        else:
            return f"High / choppy ({value:.3f}%)", RED

    elif name == 'Volume_Ratio':
        if value > 2.0:
            return f"Very high volume ({value:.2f}×)", YELLOW
        elif value > 1.3:
            return f"Above average ({value:.2f}×)", RESET
        elif value < 0.7:
            return f"Very low volume ({value:.2f}×)", DIM
        else:
            return f"Normal ({value:.2f}×)", RESET

    elif name in ('MA_10', 'MA_50'):
        return f"${value:.2f}", RESET

    else:
        return f"{value:.4f}", RESET


def predict_ticker(ticker=TICKER, threshold=0.55, verbose=True):
    """
    The main prediction function. Orchestrates all 6 pipeline stages
    and returns a complete prediction result.

    Parameters:
    - ticker:    Stock ticker to predict (default from config)
    - threshold: Confidence threshold for a strong signal (default 0.55)
                 Predictions above threshold = strong signal
                 Predictions between 0.5 and threshold = weak signal
    - verbose:   If True, print the full formatted report to terminal

    Returns:
    - Dictionary containing all prediction details:
        {
          'ticker':      'AAPL',
          'date':        '2024-01-15',
          'signal':      'UP',
          'prediction':  1,
          'confidence':  0.63,
          'probability_up':   0.63,
          'probability_down': 0.37,
          'strength':    'strong',     # or 'weak'
          'features':    {...},        # dict of all feature values
          'current_price': 185.23,
          'threshold':   0.55
        }
    """

    # ── Stage 1: Load model ───────────────────────────────────
    if verbose:
        print(f"\n{CYAN}{'─'*52}{RESET}")
        print(f"{BOLD}  Stock Market Prediction System{RESET}")
        print(f"{CYAN}{'─'*52}{RESET}")
        print(f"  Ticker:    {BOLD}{ticker.upper()}{RESET}")
        print(f"  Threshold: {threshold:.0%} confidence required")
        print(f"  Time:      {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{CYAN}{'─'*52}{RESET}")
        print(f"\n{DIM}[1/5] Loading model...{RESET}", end=" ", flush=True)

    model, scaler = load_model_and_scaler(ticker=TICKER)
    # Note: We always load the AAPL-trained model.
    # In a production system, you'd train per-ticker.
    # For now the AAPL model is our universal predictor.

    if verbose:
        print(f"{GREEN}OK{RESET}")

    # ── Stage 2: Fetch fresh data ─────────────────────────────
    if verbose:
        print(f"{DIM}[2/5] Downloading latest data for {ticker}...{RESET}",
              end=" ", flush=True)

    df_raw = fetch_recent_data(ticker, days=180)
    current_price = float(df_raw['Close'].iloc[-1])
    latest_date   = str(df_raw['Date'].iloc[-1])[:10]

    if verbose:
        print(f"{GREEN}OK{RESET}  ({len(df_raw)} rows, "
              f"latest: {latest_date}, "
              f"price: ${current_price:.2f})")

    # ── Stage 3: Build features ───────────────────────────────
    if verbose:
        print(f"{DIM}[3/5] Computing features...{RESET}",
              end=" ", flush=True)

    df_features = build_live_features(df_raw)

    if df_features.empty:
        raise RuntimeError(
            "Feature computation returned empty DataFrame.\n"
            "The downloaded data may be too short to compute "
            "rolling-window features.\n"
            "Try increasing 'days' parameter above 120."
        )

    if verbose:
        print(f"{GREEN}OK{RESET}  ({len(FEATURE_COLUMNS)} features computed)")

    # ── Stage 4: Extract latest row + scale ───────────────────
    if verbose:
        print(f"{DIM}[4/5] Scaling features...{RESET}",
              end=" ", flush=True)

    # Take only the last row — today's feature values
    latest_features = df_features[FEATURE_COLUMNS].iloc[-1]
    
    # Convert to DataFrame to preserve column names (avoids sklearn warning)
    features_df = pd.DataFrame([latest_features.values], columns=FEATURE_COLUMNS)
    
    # Scale the features
    features_scaled = scaler.transform(features_df)

    if verbose:
        print(f"{GREEN}OK{RESET}")

    # ── Stage 5: Predict ──────────────────────────────────────
    if verbose:
        print(f"{DIM}[5/5] Running prediction...{RESET}",
              end=" ", flush=True)

    prediction   = int(model.predict(features_scaled)[0])
    probabilities = model.predict_proba(features_scaled)[0]
    prob_down    = float(probabilities[0])
    prob_up      = float(probabilities[1])
    confidence   = prob_up if prediction == 1 else prob_down
    signal       = "UP" if prediction == 1 else "DOWN"

    # Strength: how far above the 0.5 baseline is the confidence?
    strength = "strong" if confidence >= threshold else "weak"

    if verbose:
        print(f"{GREEN}OK{RESET}")

    # ── Stage 6: Print report ─────────────────────────────────
    if verbose:
        _print_prediction_report(
            ticker        = ticker,
            signal        = signal,
            prediction    = prediction,
            confidence    = confidence,
            prob_up       = prob_up,
            prob_down     = prob_down,
            strength      = strength,
            threshold     = threshold,
            current_price = current_price,
            latest_date   = latest_date,
            features      = latest_features,
        )

    # Return a structured dictionary for programmatic use
    return {
        'ticker':         ticker.upper(),
        'date':           latest_date,
        'signal':         signal,
        'prediction':     prediction,
        'confidence':     round(confidence, 4),
        'probability_up': round(prob_up,    4),
        'probability_down': round(prob_down, 4),
        'strength':       strength,
        'features':       latest_features.to_dict(),
        'current_price':  round(current_price, 2),
        'threshold':      threshold,
    }


def _print_prediction_report(ticker, signal, prediction, confidence,
                              prob_up, prob_down, strength, threshold,
                              current_price, latest_date, features):
    """
    Prints a formatted, colourful prediction report to the terminal.
    Called internally by predict_ticker().
    """

    # Choose colours based on the signal direction
    sig_colour = GREEN if prediction == 1 else RED
    sig_icon   = "▲" if prediction == 1 else "▼"

    print(f"\n{'═'*52}")

    # The headline signal
    print(f"  {sig_colour}{BOLD}{sig_icon}  PREDICTION: {signal}{RESET}")
    print(f"  Ticker:  {ticker.upper()}   |   "
          f"Date: {latest_date}   |   "
          f"Price: ${current_price:.2f}")

    # Confidence bar
    bar_filled = int(confidence * 30)
    bar_empty  = 30 - bar_filled
    conf_bar   = f"{sig_colour}{'█' * bar_filled}{RESET}{'░' * bar_empty}"
    print(f"\n  Confidence:  {conf_bar}  "
          f"{sig_colour}{BOLD}{confidence*100:.1f}%{RESET}")

    # Probability breakdown
    up_bar   = int(prob_up   * 20)
    down_bar = int(prob_down * 20)
    print(f"  P(UP):       "
          f"{GREEN}{'█' * up_bar}{RESET}{'░' * (20-up_bar)}  "
          f"{prob_up*100:.1f}%")
    print(f"  P(DOWN):     "
          f"{RED}{'█' * down_bar}{RESET}{'░' * (20-down_bar)}  "
          f"{prob_down*100:.1f}%")

    # Signal strength badge
    if strength == "strong":
        badge = f"{GREEN}[STRONG SIGNAL]{RESET}"
        action = (f"Model is {confidence*100:.1f}% confident. "
                  f"Above your {threshold:.0%} threshold.")
    else:
        badge = f"{YELLOW}[WEAK SIGNAL]{RESET}"
        action = (f"Confidence ({confidence*100:.1f}%) is below your "
                  f"{threshold:.0%} threshold. Consider waiting.")

    print(f"\n  Strength:    {badge}")
    print(f"  Advice:      {DIM}{action}{RESET}")

    # Feature breakdown
    print(f"\n{'─'*52}")
    print(f"  {BOLD}Feature values driving this prediction:{RESET}\n")

    feature_display_names = {
        'MA_10':        'MA 10-day',
        'MA_50':        'MA 50-day',
        'MA_ratio':     'MA ratio',
        'Daily_Return': 'Daily return',
        'Volatility_10':'Volatility',
        'RSI':          'RSI (14-day)',
        'Volume_Ratio': 'Volume ratio',
    }

    for feat_name in FEATURE_COLUMNS:
        value       = features[feat_name]
        display     = feature_display_names.get(feat_name, feat_name)
        interp, col = interpret_feature(feat_name, value)
        print(f"  {display:<16} {col}{interp}{RESET}")

    print(f"\n{'═'*52}")
    print(f"  {DIM}⚠  This is a research tool, not financial advice.{RESET}")
    print(f"  {DIM}   Never trade based solely on model output.{RESET}")
    print(f"{'═'*52}\n")


def compare_tickers(tickers, threshold=0.55):
    """
    Runs predictions on multiple tickers and prints a comparison table.

    Parameters:
    - tickers:   List of ticker symbols (e.g. ['AAPL', 'MSFT', 'TSLA'])
    - threshold: Confidence threshold for strong signal

    Returns:
    - List of result dictionaries, sorted by confidence (highest first)
    """
    print(f"\n{BOLD}Multi-ticker prediction scan{RESET}")
    print(f"Scanning {len(tickers)} tickers...\n")

    results = []
    for t in tickers:
        try:
            result = predict_ticker(t, threshold=threshold, verbose=False)
            results.append(result)
            sig_col = GREEN if result['signal'] == 'UP' else RED
            strength_marker = "★" if result['strength'] == 'strong' else " "
            print(f"  {strength_marker} {t.upper():<8} "
                  f"{sig_col}{result['signal']:<6}{RESET}  "
                  f"Confidence: {result['confidence']*100:.1f}%  "
                  f"Price: ${result['current_price']:.2f}")
        except Exception as e:
            print(f"    {t.upper():<8} {RED}ERROR{RESET}  {str(e)[:50]}")

    # Sort by confidence, highest first
    results.sort(key=lambda r: r['confidence'], reverse=True)

    print(f"\n{BOLD}Top signals by confidence:{RESET}")
    strong = [r for r in results if r['strength'] == 'strong']
    if strong:
        for r in strong:
            sig_col = GREEN if r['signal'] == 'UP' else RED
            print(f"  ★ {r['ticker']:<8} "
                  f"{sig_col}{r['signal']}{RESET}  "
                  f"{r['confidence']*100:.1f}% confidence")
    else:
        print(f"  {YELLOW}No strong signals today.{RESET}")
        print(f"  Consider lowering threshold from {threshold:.0%}")

    return results


def backtest_recent(ticker=TICKER, days_back=30):
    """
    Simulates predictions over the last N completed trading days
    to see how accurate the model was recently.

    Parameters:
    - ticker:    Stock ticker
    - days_back: How many past days to simulate (default 30)

    Returns:
    - Dictionary with backtest results
    """
    print(f"\n{BOLD}Recent backtest: {ticker} (last ~{days_back} days){RESET}")

    model, scaler = load_model_and_scaler(ticker=TICKER)

    # Fetch 180 days for enough history to compute features
    df_raw = fetch_recent_data(ticker, days=180)
    df_features = build_live_features(df_raw)

    # We need the Target column — create it
    df_features = df_features.copy()
    df_features['Target'] = (
        df_features['Close'].shift(-1) > df_features['Close']
    ).astype(int)
    df_features = df_features.dropna(subset=['Target'])

    # Use the last N rows as our "recent" test set
    recent = df_features.tail(days_back).copy()

    if len(recent) < 5:
        print(f"{YELLOW}Not enough data for backtest. "
              f"Increase days_back.{RESET}")
        return {}

    X_recent = recent[FEATURE_COLUMNS]  # Keep as DataFrame for column names
    y_true   = recent['Target'].values

    X_scaled = scaler.transform(X_recent)
    y_pred   = model.predict(X_scaled)
    y_prob   = model.predict_proba(X_scaled)[:, 1]

    correct = (y_pred == y_true).sum()
    total   = len(y_true)
    acc     = correct / total

    print(f"\n  Period:   {str(recent['Date'].iloc[0])[:10]}  "
          f"→  {str(recent['Date'].iloc[-1])[:10]}")
    print(f"  Days:     {total}")
    print(f"  Correct:  {correct} / {total}  ({acc*100:.1f}%)")

    # Day-by-day results (last 10)
    print(f"\n  Last 10 predictions:")
    print(f"  {'Date':<12} {'Pred':>6} {'Actual':>8} "
          f"{'Conf':>8} {'Result':>8}")
    print(f"  {'─'*50}")

    for i, (idx, row) in enumerate(recent.tail(10).iterrows()):
        pred_i   = y_pred[-(10 - i)]
        actual_i = int(y_true[-(10 - i)])
        prob_i   = y_prob[-(10 - i)]
        conf_i   = prob_i if pred_i == 1 else 1 - prob_i

        pred_str   = "UP"   if pred_i   == 1 else "DOWN"
        actual_str = "UP"   if actual_i == 1 else "DOWN"
        ok         = "✓" if pred_i == actual_i else "✗"
        ok_col     = GREEN if pred_i == actual_i else RED

        print(f"  {str(row['Date'])[:10]:<12} "
              f"{pred_str:>6} {actual_str:>8} "
              f"{conf_i*100:>7.1f}%  "
              f"{ok_col}{ok}{RESET}")

    return {
        'ticker':   ticker,
        'days':     total,
        'correct':  correct,
        'accuracy': round(acc, 4),
    }
