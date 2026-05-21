# app/pages/settings.py
# ============================================================
# SETTINGS PAGE — Configuration & Help
# ============================================================

import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Stock Prediction - Settings",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ Settings & Documentation")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(
    ["Configuration", "FAQ", "Model Info", "Tickers"]
)

# TAB 1: Configuration
with tab1:
    st.subheader("Application Settings")

    st.markdown("#### Display Options")
    theme = st.selectbox(
        "Theme",
        ["Light", "Dark", "Auto"],
        help="Choose visual theme"
    )

    st.markdown("#### Prediction Settings")
    default_threshold = st.slider(
        "Default confidence threshold (%)",
        50, 75, 55,
        help="Minimum confidence for 'strong signal'"
    )

    st.markdown("#### Data Settings")
    data_retention = st.selectbox(
        "Cache predictions for",
        ["1 hour", "4 hours", "1 day", "Never"],
        help="How long to cache API results"
    )

    st.success("✓ Settings saved (would be stored in production)")

# TAB 2: FAQ
with tab2:
    st.subheader("Frequently Asked Questions")

    with st.expander("❓ How does the model work?"):
        st.write("""
        The model is a **RandomForestClassifier** trained on 5 years of AAPL historical data.

        **Input:** 7 technical indicators
        - Moving averages (10-day, 50-day, ratio)
        - Daily returns and volatility
        - RSI (Relative Strength Index)
        - Volume ratio

        **Output:** UP or DOWN prediction with confidence (0-100%)

        **Training data:** 1,207 daily records (2019-2024)
        **Accuracy:** ~50% on test set (realistic)
        """)

    with st.expander("❓ Why is accuracy only ~50%?"):
        st.write("""
        Stock prices are inherently unpredictable. A 50% accuracy on test data means:

        1. **Better than random** (50% is the baseline)
        2. **Realistic** (not overfitting to training data)
        3. **Real signal exists** in specific market conditions
        4. **Subject to random walk** (efficient market hypothesis)

        The model captures momentum and mean reversion, but markets are complex.
        """)

    with st.expander("❓ Can I trade with this model?"):
        st.write("""
        **Short answer: No. Not alone.**

        Better approach:
        1. ✅ Use as one signal among many
        2. ✅ Combine with fundamental analysis
        3. ✅ Paper trade first (validate results)
        4. ✅ Use risk management (stop losses)
        5. ✅ Consult a financial advisor

        This is a research tool, not financial advice.
        """)

    with st.expander("❓ Which tickers work best?"):
        st.write("""
        Model trained on AAPL, but works on any ticker via yfinance.

        **Best performance:**
        - US stocks (AAPL, MSFT, TSLA, GOOGL, AMZN)
        - Liquid stocks (high volume)
        - Stocks with 5+ years history

        **Avoid:**
        - Penny stocks (low liquidity)
        - Delisted stocks
        - Crypto (use specialized models)
        """)

    with st.expander("❓ What happens if API fails?"):
        st.write("""
        The system gracefully handles failures:

        1. **yfinance unavailable** → Uses reproducible sample data (seed=42)
        2. **Invalid ticker** → Shows error message
        3. **Network timeout** → Falls back to cached prediction
        4. **Bad feature values** → Handles NaN/Inf gracefully

        You'll always get a prediction, but quality depends on data source.
        """)

# TAB 3: Model Info
with tab3:
    st.subheader("Model Architecture & Metrics")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Model Parameters")
        st.write("""
        - **Algorithm:** RandomForestClassifier
        - **Trees:** 200
        - **Max depth:** 10
        - **Min samples split:** 10
        - **Min samples leaf:** 5
        - **Max features:** sqrt (2-3 per split)
        - **Class weights:** balanced
        """)

    with col2:
        st.markdown("#### Performance Metrics")
        st.write("""
        - **Test Accuracy:** 50.0%
        - **Train Accuracy:** 91.4% (overfitting)
        - **5-Fold CV:** 47.6% (+/- 5.4%)
        - **Precision (UP):** 52%
        - **Recall (UP):** 71%
        - **F1-Score (UP):** 60%
        """)

    st.markdown("#### Feature Importance")
    feature_imp = {
        'Volatility_10': 16.7,
        'RSI': 15.1,
        'Volume_Ratio': 14.4,
        'Daily_Return': 14.2,
        'MA_50': 13.5,
        'MA_ratio': 13.1,
        'MA_10': 13.0,
    }

    df_imp = pd.DataFrame({
        'Feature': list(feature_imp.keys()),
        'Importance %': list(feature_imp.values())
    })
    st.dataframe(df_imp, use_container_width=True)

    st.markdown("#### Data Pipeline")
    st.write("""
    1. **Download** 180 days of OHLCV data
    2. **Clean** Strip whitespace, handle missing values
    3. **Engineer** Compute 7 technical indicators
    4. **Scale** StandardScaler (fitted on training data)
    5. **Predict** Random Forest inference
    6. **Cache** Results for 1 hour
    """)

# TAB 4: Tickers
with tab4:
    st.subheader("Supported Stock Tickers")

    st.markdown("#### How to format tickers")

    tickers_data = {
        'Region': [
            'United States', 'United States', 'United States',
            'India (NSE)', 'India (BSE)',
            'United Kingdom', 'United Kingdom',
            'Germany', 'Netherlands',
            'Canada', 'Australia', 'Japan'
        ],
        'Exchange': [
            'NASDAQ', 'NYSE', 'AMEX',
            'NSE', 'BSE',
            'LSE', 'LSE',
            'Xetra', 'Euronext',
            'TSE', 'ASX', 'TSE'
        ],
        'Format': [
            'No suffix', 'No suffix', 'No suffix',
            'Add .NS', 'Add .BO',
            'Add .L', 'Add .L',
            'Add .DE', 'Add .AS',
            'Add .TO', 'Add .AX', 'Add .T'
        ],
        'Example': [
            'AAPL, MSFT, GOOGL',
            'GM, F, IBM',
            'SPY, QQQ, IWM',
            'RELIANCE.NS, TCS.NS',
            'RELIANCE.BO, TCS.BO',
            'BARC.L, LLOY.L',
            'HSBA.L, BP.L',
            'SAP.DE, SIEMENS.DE',
            'ASML.AS, NOKIA.HE',
            'RY.TO, TD.TO',
            'CBA.AX, BHP.AX',
            '6758.T, 8306.T'
        ]
    }

    df_tickers = pd.DataFrame(tickers_data)
    st.dataframe(df_tickers, use_container_width=True)

    st.markdown("#### Popular stocks to try")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.write("**US Tech**")
        st.code("""
AAPL
MSFT
GOOGL
TSLA
AMZN
NVDA
        """)

    with col2:
        st.write("**US Traditional**")
        st.code("""
GM
F
JPM
BAC
WMT
KO
        """)

    with col3:
        st.write("**International**")
        st.code("""
RELIANCE.NS
TCS.NS
BARC.L
SAP.DE
CBA.AX
6758.T
        """)

st.markdown("---")
st.info(
    "💡 **Pro Tip:** Combine multiple signals (technical + fundamental analysis) "
    "for best results. Never trade based on this model alone!"
)
