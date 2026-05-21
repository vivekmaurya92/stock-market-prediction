# app/pages/analysis.py
# ============================================================
# ANALYSIS PAGE — Deep Dive Charts & Indicators
# ============================================================

import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime, timedelta

from src.predictor import predict_ticker, backtest_recent
from src.feature_engineering import build_live_features
from src.data_loader import load_data

st.set_page_config(
    page_title="Stock Prediction - Analysis",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Detailed Analysis")

# Sidebar controls
ticker = st.sidebar.text_input(
    "Stock Ticker",
    value="AAPL",
    placeholder="Enter ticker symbol"
).upper()

lookback_days = st.sidebar.slider(
    "Historical lookback (days)",
    30, 365, 180
)

st.write(f"Analyzing **{ticker}** with {lookback_days} days of history")

# Tabs for different analyses
tab1, tab2, tab3, tab4 = st.tabs(
    ["Price Chart", "Technical Indicators", "Performance", "Predictions"]
)

# TAB 1: Price Chart
with tab1:
    st.subheader("Price Movement")
    try:
        df_hist = yf.download(
            ticker,
            start=(datetime.now() - timedelta(days=lookback_days)).strftime('%Y-%m-%d'),
            progress=False
        )

        if len(df_hist) > 0:
            fig = go.Figure()

            # Close price
            fig.add_trace(go.Scatter(
                x=df_hist.index,
                y=df_hist['Close'],
                mode='lines',
                name='Close Price',
                line=dict(color='#1f77b4', width=2)
            ))

            # 20-day MA
            ma20 = df_hist['Close'].rolling(20).mean()
            fig.add_trace(go.Scatter(
                x=df_hist.index,
                y=ma20,
                mode='lines',
                name='MA 20',
                line=dict(color='orange', dash='dash')
            ))

            # 50-day MA
            ma50 = df_hist['Close'].rolling(50).mean()
            fig.add_trace(go.Scatter(
                x=df_hist.index,
                y=ma50,
                mode='lines',
                name='MA 50',
                line=dict(color='red', dash='dash')
            ))

            fig.update_layout(
                title=f"{ticker} Price Chart ({lookback_days} days)",
                xaxis_title="Date",
                yaxis_title="Price (USD)",
                hovermode='x unified',
                height=500
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning(f"No data found for {ticker}")

    except Exception as e:
        st.error(f"Error loading price data: {str(e)}")

# TAB 2: Technical Indicators
with tab2:
    st.subheader("Technical Analysis")
    try:
        result = predict_ticker(ticker, verbose=False)
        features = result['features']

        col1, col2, col3 = st.columns(3)

        # RSI gauge
        rsi = features['RSI']
        fig_rsi = go.Figure(go.Indicator(
            mode="gauge+number",
            value=rsi,
            title={'text': "RSI (14)"},
            domain={'x': [0, 1], 'y': [0, 1]},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 30], 'color': "lightgray"},
                    {'range': [30, 70], 'color': "gray"},
                    {'range': [70, 100], 'color': "lightgray"}],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 90}}
        ))
        fig_rsi.update_layout(height=300)
        col1.plotly_chart(fig_rsi, use_container_width=True)

        # Volatility display
        volatility = features['Volatility_10']
        col2.metric("Volatility (10d)", f"{volatility:.3f}%")
        col2.metric("MA Ratio", f"{features['MA_ratio']:.4f}")

        # Volume Ratio
        vol_ratio = features['Volume_Ratio']
        fig_vol = go.Figure(go.Indicator(
            mode="number+delta",
            value=vol_ratio,
            title="Volume Ratio",
            delta={'reference': 1.0}
        ))
        col3.plotly_chart(fig_vol, use_container_width=True)

    except Exception as e:
        st.error(f"Error computing indicators: {str(e)}")

# TAB 3: Performance
with tab3:
    st.subheader("Backtest Performance")
    try:
        backtest = backtest_recent(ticker, days_back=30)

        col1, col2, col3 = st.columns(3)
        col1.metric("Test Period", f"{backtest['days']} days")
        col2.metric("Correct", f"{backtest['correct']}/{backtest['days']}")
        col3.metric("Accuracy", f"{backtest['accuracy']*100:.1f}%")

        # Performance over time
        if 'history' in backtest:
            df_backtest = pd.DataFrame(backtest['history'])
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                y=df_backtest['accuracy'],
                mode='lines+markers',
                name='Cumulative Accuracy',
                line=dict(color='green', width=2)
            ))
            fig.update_layout(
                title="Backtest Accuracy Over Time",
                xaxis_title="Days",
                yaxis_title="Accuracy %",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.warning(f"Backtest data not available: {str(e)}")

# TAB 4: Current Predictions
with tab4:
    st.subheader("Current Prediction")
    try:
        result = predict_ticker(ticker, verbose=False)

        col1, col2 = st.columns([1, 2])

        with col1:
            signal = result['signal']
            if signal == "UP":
                st.success(f"## ▲ UP")
            else:
                st.error(f"## ▼ DOWN")

            st.metric("Confidence", f"{result['confidence']*100:.1f}%")
            st.metric("Strength", result['strength'].upper())
            st.metric("Price", f"${result['current_price']:.2f}")

        with col2:
            st.write("**Feature Values**")
            features = result['features']
            feature_data = {
                'Feature': list(features.keys()),
                'Value': [f"{v:.3f}" for v in features.values()]
            }
            df_features = pd.DataFrame(feature_data)
            st.dataframe(df_features, use_container_width=True)

    except Exception as e:
        st.error(f"Error generating prediction: {str(e)}")
