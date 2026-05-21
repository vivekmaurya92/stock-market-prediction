# app/streamlit_main.py
# ============================================================
# STREAMLIT WEB APP — Phase 9 (Multi-Page Dashboard)
# ============================================================
# Run with:
#   streamlit run app/streamlit_main.py
#
# Then open http://localhost:8501 in your browser
# Multi-page navigation with home, analysis, and settings

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from datetime import datetime

# Configure Streamlit page
st.set_page_config(
    page_title="Stock Prediction Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .signal-up {
        background-color: #E1F5EE;
        border: 2px solid #1D9E75;
        padding: 20px;
        border-radius: 8px;
        text-align: center;
    }
    .signal-down {
        background-color: #FCEBEB;
        border: 2px solid #E24B4A;
        padding: 20px;
        border-radius: 8px;
        text-align: center;
    }
    .signal-up h2 {
        color: #1D9E75;
        margin-top: 0;
    }
    .signal-down h2 {
        color: #E24B4A;
        margin-top: 0;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar navigation
st.sidebar.title("📈 Stock Prediction Engine")
st.sidebar.write("Phase 9 ML-powered dashboard")

st.sidebar.markdown("---")

# Page selection
page = st.sidebar.radio(
    "Navigation",
    ["🏠 Home", "📊 Analysis", "📋 Portfolio", "⚙️ Settings"],
    help="Select a page"
)

st.sidebar.markdown("---")

# About section
st.sidebar.subheader("About")
st.sidebar.info(
    """
    **Stock Prediction Dashboard**
    
    - Model: RandomForest (200 trees)
    - Trained on: 5 years AAPL data
    - Features: 7 technical indicators
    - Accuracy: ~50% (realistic)
    
    **Disclaimer:** Research tool only. 
    Not financial advice.
    """
)

# ============================================================
# PAGE: HOME
# ============================================================
if page == "🏠 Home":
    from src.predictor import predict_ticker, compare_tickers

    st.title("📈 Stock Price Prediction Dashboard")
    st.write(f"*Updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")

    # Quick prediction
    st.markdown("### Quick Prediction")
    col1, col2, col3 = st.columns([2, 1, 1])

    with col1:
        ticker = st.text_input("Ticker", "AAPL", max_chars=8).upper()
    with col2:
        threshold = st.slider("Confidence", 0.50, 0.75, 0.55, 0.01)
    with col3:
        st.write("")
        st.write("")
        predict_btn = st.button("🔍 Predict", use_container_width=True)

    if predict_btn:
        try:
            with st.spinner(f"Analyzing {ticker}..."):
                result = predict_ticker(ticker, threshold=threshold, verbose=False)

            signal = result['signal']
            confidence = result['confidence']

            if signal == "UP":
                st.success(f"### ▲ UP ({confidence*100:.1f}%)")
            else:
                st.error(f"### ▼ DOWN ({confidence*100:.1f}%)")

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Price", f"${result['current_price']:.2f}")
            col2.metric("Confidence", f"{confidence*100:.1f}%")
            col3.metric("Strength", result['strength'].upper())
            col4.metric("P(UP)", f"{result['probability_up']*100:.1f}%")

            # Features
            st.markdown("#### Technical Indicators")
            features = result['features']
            if not isinstance(features, dict):
                st.error(f"Features error: {features}")
            else:
                col1, col2, col3 = st.columns(3)
                col1.metric("MA 10", f"${features['MA_10']:.2f}")
                col2.metric("MA 50", f"${features['MA_50']:.2f}")
                col3.metric("MA Ratio", f"{features['MA_ratio']:.4f}")

                col1.metric("Daily Return", f"{features['Daily_Return']:.2f}%")
                col2.metric("Volatility", f"{features['Volatility_10']:.3f}%")
                col3.metric("RSI", f"{features['RSI']:.1f}")

                st.metric("Volume Ratio", f"{features['Volume_Ratio']:.2f}x", use_container_width=True)

        except Exception as e:
            st.error(f"❌ Error: {str(e)}")

    # Portfolio scan
    st.markdown("---")
    st.markdown("### Portfolio Scan")

    if st.button("📊 Scan Top 5", use_container_width=True):
        try:
            with st.spinner("Scanning portfolio..."):
                tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]
                results = compare_tickers(tickers, threshold=0.55)

            import pandas as pd
            data = []
            for r in results:
                data.append({
                    "Ticker": r['ticker'],
                    "Signal": "▲ UP" if r['signal'] == "UP" else "▼ DOWN",
                    "Confidence": f"{r['confidence']*100:.1f}%",
                    "Price": f"${r['current_price']:.2f}",
                })
            st.dataframe(pd.DataFrame(data), use_container_width=True)
        except Exception as e:
            st.error(f"Error: {str(e)}")

    # Statistics
    st.markdown("---")
    st.markdown("### Model Statistics")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Test Accuracy", "50.0%")
    col2.metric("Train Accuracy", "91.4%")
    col3.metric("5-Fold CV", "47.6%")
    col4.metric("Recall (UP)", "71%")

# ============================================================
# PAGE: ANALYSIS
# ============================================================
elif page == "📊 Analysis":
    import yfinance as yf
    import plotly.graph_objects as go
    from datetime import timedelta
    import pandas as pd

    st.title("📊 Detailed Analysis")

    ticker = st.text_input("Stock Ticker", "AAPL").upper()
    lookback = st.slider("Lookback days", 30, 365, 180)

    try:
        # Price chart
        st.subheader("Price Movement")
        df_hist = yf.download(
            ticker,
            start=(datetime.now() - timedelta(days=lookback)).strftime('%Y-%m-%d'),
            progress=False
        )

        if len(df_hist) > 0:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df_hist.index,
                y=df_hist['Close'],
                mode='lines',
                name='Close',
                line=dict(color='#1f77b4')
            ))

            fig.add_trace(go.Scatter(
                x=df_hist.index,
                y=df_hist['Close'].rolling(20).mean(),
                mode='lines',
                name='MA 20',
                line=dict(color='orange', dash='dash')
            ))

            fig.update_layout(
                title=f"{ticker} Price ({lookback} days)",
                xaxis_title="Date",
                yaxis_title="Price (USD)",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)

        # Technical indicators
        st.subheader("Technical Indicators")
        from src.predictor import predict_ticker

        result = predict_ticker(ticker, verbose=False)
        features = result['features']

        col1, col2, col3 = st.columns(3)
        col1.metric("RSI", f"{features['RSI']:.1f}")
        col2.metric("Volatility", f"{features['Volatility_10']:.3f}%")
        col3.metric("Volume Ratio", f"{features['Volume_Ratio']:.2f}x")

    except Exception as e:
        st.error(f"Error: {str(e)}")

# ============================================================
# PAGE: PORTFOLIO
# ============================================================
elif page == "📋 Portfolio":
    st.title("📋 Portfolio Manager")

    st.write("Create and track your custom portfolio of stocks")

    tickers = st.text_input(
        "Enter tickers (comma-separated)",
        "AAPL,MSFT,GOOGL,AMZN,NVDA"
    )

    if st.button("Analyze Portfolio", use_container_width=True):
        try:
            from src.predictor import compare_tickers
            import pandas as pd

            ticker_list = [t.strip().upper() for t in tickers.split(",")]

            with st.spinner("Analyzing..."):
                results = compare_tickers(ticker_list, threshold=0.55)

            data = []
            for r in results:
                data.append({
                    "Ticker": r['ticker'],
                    "Signal": "▲ UP" if r['signal'] == "UP" else "▼ DOWN",
                    "Confidence": f"{r['confidence']*100:.1f}%",
                    "P(UP)": f"{r['probabilities']['UP']*100:.1f}%",
                    "Price": f"${r['current_price']:.2f}",
                })

            df = pd.DataFrame(data)
            st.dataframe(df, use_container_width=True)

            # Summary
            up_count = sum(1 for r in results if r['signal'] == "UP")
            st.write(f"\n**Summary:** {up_count}/{len(ticker_list)} stocks showing UP signal")

        except Exception as e:
            st.error(f"Error: {str(e)}")

# ============================================================
# PAGE: SETTINGS
# ============================================================
elif page == "⚙️ Settings":
    st.title("⚙️ Settings & Documentation")

    tab1, tab2, tab3 = st.tabs(["Configuration", "FAQ", "Model Info"])

    with tab1:
        st.subheader("Application Settings")
        theme = st.selectbox("Theme", ["Light", "Dark", "Auto"])
        cache_time = st.select_slider("Cache predictions", [1, 4, 24], value=1)
        st.success("✓ Settings saved")

    with tab2:
        st.subheader("Frequently Asked Questions")

        with st.expander("❓ How does the model work?"):
            st.write("RandomForest with 200 trees trained on 5 years AAPL data")

        with st.expander("❓ Why is accuracy 50%?"):
            st.write("Stock markets are hard! 50% is better than random and realistic")

        with st.expander("❓ Can I trade with this?"):
            st.write("Not alone - combine with other analysis and paper trade first")

    with tab3:
        st.subheader("Model Information")
        col1, col2 = st.columns(2)

        with col1:
            st.write("**Hyperparameters**")
            st.code("""
Trees: 200
Max Depth: 10
Max Features: sqrt
            """)

        with col2:
            st.write("**Performance**")
            st.code("""
Test Accuracy: 50.0%
Train Accuracy: 91.4%
5-Fold CV: 47.6%
            """)

st.markdown("---")
st.warning(
    "⚠️ **Disclaimer:** This is a research tool. "
    "Never make financial decisions based solely on this model. "
    "Consult a financial advisor."
)
