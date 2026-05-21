# app/pages/home.py
# ============================================================
# HOME PAGE — Stock Prediction Dashboard
# ============================================================

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime

from src.predictor import predict_ticker, compare_tickers
from src.config import TICKER


# Configure page
st.set_page_config(
    page_title="Stock Prediction - Home",
    page_icon="📈",
    layout="wide"
)

# Page title
st.title("📈 Stock Price Prediction Dashboard")
st.write(f"*Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")

# Create columns for layout
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### Welcome to Phase 9 Dashboard")
    st.write("""
    This ML-powered stock prediction engine uses historical data and technical indicators
    to forecast daily price movements. Built with RandomForest classification on 5 years
    of AAPL training data.
    """)

with col2:
    st.metric(
        "Model Accuracy",
        "56.7%",
        "+6.7%",
        delta_color="normal"
    )

# Quick prediction section
st.markdown("---")
st.markdown("### Quick Prediction")

col1, col2, col3 = st.columns([2, 1, 1])

with col1:
    quick_ticker = st.text_input(
        "Enter ticker symbol",
        value="AAPL",
        placeholder="e.g., MSFT, TSLA, GOOGL"
    ).upper()

with col2:
    threshold = st.slider(
        "Confidence",
        0.50, 0.75, 0.55, 0.01
    )

with col3:
    st.write("")
    st.write("")
    predict_btn = st.button("🔍 Predict", use_container_width=True)

if predict_btn:
    try:
        with st.spinner(f"Analyzing {quick_ticker}..."):
            result = predict_ticker(quick_ticker, threshold=threshold, verbose=False)

        # Display signal prominently
        signal = result['signal']
        confidence = result['confidence']
        strength = result['strength']

        if signal == "UP":
            st.success(f"### ▲ SIGNAL: UP ({confidence*100:.1f}%)")
        else:
            st.error(f"### ▼ SIGNAL: DOWN ({confidence*100:.1f}%)")

        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Current Price", f"${result['current_price']:.2f}")
        col2.metric("Confidence", f"{confidence*100:.1f}%")
        col3.metric("Signal Strength", strength.upper())
        col4.metric("P(UP)", f"{result['probabilities']['UP']*100:.1f}%")

        # Features
        st.markdown("#### Technical Features")
        features = result['features']

        fc1, fc2, fc3 = st.columns(3)
        fc1.metric("MA 10", f"${features['MA_10']:.2f}")
        fc2.metric("MA 50", f"${features['MA_50']:.2f}")
        fc3.metric("MA Ratio", f"{features['MA_ratio']:.4f}")

        fc1.metric("Daily Return", f"{features['Daily_Return']:.2f}%")
        fc2.metric("Volatility", f"{features['Volatility_10']:.3f}%")
        fc3.metric("RSI", f"{features['RSI']:.1f}")

        st.metric("Volume Ratio", f"{features['Volume_Ratio']:.2f}x")

    except Exception as e:
        st.error(f"❌ Error: {str(e)}")

# Multi-ticker comparison
st.markdown("---")
st.markdown("### Portfolio Scan")

default_tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]
portfolio_threshold = st.slider(
    "Portfolio threshold",
    0.50, 0.75, 0.55, 0.01,
    key="portfolio_threshold"
)

if st.button("📊 Scan Portfolio", use_container_width=True):
    try:
        with st.spinner("Scanning portfolio..."):
            results = compare_tickers(default_tickers, threshold=portfolio_threshold)

        # Create comparison table
        data = []
        for r in results:
            data.append({
                "Ticker": r['ticker'],
                "Signal": "▲ UP" if r['signal'] == "UP" else "▼ DOWN",
                "Confidence": f"{r['confidence']*100:.1f}%",
                "P(UP)": f"{r['probabilities']['UP']*100:.1f}%",
                "Price": f"${r['current_price']:.2f}",
                "Strength": r['strength'].upper()
            })

        df_portfolio = pd.DataFrame(data)
        st.dataframe(df_portfolio, use_container_width=True)

    except Exception as e:
        st.error(f"❌ Error: {str(e)}")

# Statistics
st.markdown("---")
st.markdown("### Model Statistics")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Test Accuracy",
    "50.0%",
    "Realistic on unseen data"
)
col2.metric(
    "Training Accuracy",
    "91.4%",
    "Shows overfitting"
)
col3.metric(
    "5-Fold CV Mean",
    "47.6%",
    "+/- 5.4%"
)
col4.metric(
    "Recall (UP)",
    "71%",
    "Better at catching UP days"
)

# Feature importance
st.markdown("### Top Features")

feature_importance = {
    'Volatility_10': 0.167,
    'RSI': 0.151,
    'Volume_Ratio': 0.144,
    'Daily_Return': 0.142,
    'MA_50': 0.135,
    'MA_ratio': 0.131,
    'MA_10': 0.130,
}

fig = go.Figure(data=[
    go.Bar(
        y=list(feature_importance.keys()),
        x=list(feature_importance.values()),
        orientation='h',
        marker=dict(color='#1f77b4'),
        text=[f'{v*100:.1f}%' for v in feature_importance.values()],
        textposition='outside',
    )
])
fig.update_layout(
    title="Feature Importance in Model",
    xaxis_title="Importance",
    height=400,
    showlegend=False
)
st.plotly_chart(fig, use_container_width=True)

# Footer
st.markdown("---")
st.warning(
    """
    **⚠️ Disclaimer:** This is a research tool based on historical patterns. 
    Never make financial decisions based solely on this model. 
    Combine with fundamental analysis and consult a financial advisor.
    """
)
