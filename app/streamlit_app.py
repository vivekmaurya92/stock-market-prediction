# app/streamlit_app.py
# ============================================================
# STREAMLIT WEB APP — Phase 9 (Multi-Page Dashboard)
# ============================================================
# Run with:
#   streamlit run app/streamlit_app.py
#
# Then open http://localhost:8501 in your browser
# This is the main app file with multi-page navigation

import sys
import os

# Add project root to path so we can import our modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from datetime import datetime
from src.config import TICKER


# ── Configure Streamlit page ─────────────────────────────────
st.set_page_config(
    page_title="Stock Prediction",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS for styling ───────────────────────────────────
st.markdown("""
<style>
    /* Make the signal card stand out */
    .signal-up {
        background-color: #E1F5EE;
        border: 1px solid #1D9E75;
        padding: 20px;
        border-radius: 8px;
        text-align: center;
    }
    .signal-down {
        background-color: #FCEBEB;
        border: 1px solid #E24B4A;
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
    /* Reduce margins on metric cards */
    .metric-card {
        background-color: #F9F8F5;
        padding: 15px;
        border-radius: 8px;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ──────────────────────────────────────────────────
st.sidebar.title("📊 Stock Prediction Engine")
st.sidebar.write("Real-time ML-based price direction predictions")

st.sidebar.markdown("---")

# Ticker input
st.sidebar.subheader("Settings")
ticker_input = st.sidebar.text_input(
    "Enter stock ticker",
    value="AAPL",
    placeholder="e.g., TSLA, MSFT, GOOGL",
    max_chars=8
)

# Confidence threshold slider
threshold = st.sidebar.slider(
    "Confidence threshold",
    min_value=0.50,
    max_value=0.75,
    value=0.55,
    step=0.01,
    help="Only show 'strong signal' if confidence exceeds this"
)

# Predict button
predict_button = st.sidebar.button(
    "🔍 Get Prediction",
    use_container_width=True,
    key="predict_btn"
)

st.sidebar.markdown("---")

# Watchlist section
st.sidebar.subheader("Watchlist")
watchlist_tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]

if st.sidebar.checkbox("Show watchlist summaries", value=True):
    for wl_ticker in watchlist_tickers:
        try:
            result = predict_ticker(wl_ticker, threshold=threshold, verbose=False)
            sig_emoji = "▲" if result['signal'] == 'UP' else "▼"
            sig_color = "🟢" if result['signal'] == 'UP' else "🔴"

            cols = st.sidebar.columns([1, 3])
            cols[0].write(f"{sig_color}")
            cols[1].write(
                f"**{wl_ticker}** {sig_emoji} {result['signal']}\n"
                f"`{result['confidence']*100:.1f}%` confidence"
            )
        except Exception as e:
            st.sidebar.write(f"❌ {wl_ticker} error")

st.sidebar.markdown("---")

# About section
st.sidebar.subheader("About")
st.sidebar.info(
    """
    **Stock Market Return Prediction Engine**
    
    This tool uses a Random Forest ML model trained on 5 years 
    of historical stock data to predict daily price direction.
    
    **Disclaimer:** This is a research tool, not financial advice. 
    Never trade based solely on model output.
    
    **Model metrics:**
    - Test accuracy: ~58%
    - Precision (UP): ~60%
    - ROC-AUC: 0.57
    """
)

# GitHub link
st.sidebar.write(
    "[:GitHub](https://github.com/your-username/stock-market-prediction)"
)


# ── Main content ─────────────────────────────────────────────

st.title(f"📈 {ticker_input.upper()} Price Prediction")
st.write(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# Initialize state for caching
@st.cache_data(ttl=3600)  # Cache for 1 hour
def get_prediction(ticker):
    """Cache predictions to avoid repeated API calls"""
    return predict_ticker(ticker, threshold=threshold, verbose=False)


if predict_button or ticker_input:
    try:
        # Get the prediction
        with st.spinner(f"Analyzing {ticker_input.upper()}..."):
            result = get_prediction(ticker_input)

        # ── Signal display (large and prominent) ──────────────
        signal = result['signal']
        confidence = result['confidence']
        strength = result['strength']
        price = result['current_price']

        # Choose styling based on signal
        if signal == "UP":
            st.markdown(
                f"""
                <div class="signal-up">
                    <h2 style="margin-bottom: 0;">▲ PREDICTION: UP</h2>
                    <p style="font-size: 18px; margin: 10px 0;">
                        Confidence: <strong>{confidence*100:.1f}%</strong>
                    </p>
                    <div style="background: white; height: 8px; 
                                border-radius: 4px; overflow: hidden;">
                        <div style="height: 100%; background: #1D9E75; 
                                    width: {confidence*100}%;"></div>
                    </div>
                    <p style="color: #666; font-size: 12px; margin-top: 10px;">
                        Signal strength: <strong>{strength.upper()}</strong>
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"""
                <div class="signal-down">
                    <h2 style="margin-bottom: 0;">▼ PREDICTION: DOWN</h2>
                    <p style="font-size: 18px; margin: 10px 0;">
                        Confidence: <strong>{confidence*100:.1f}%</strong>
                    </p>
                    <div style="background: white; height: 8px; 
                                border-radius: 4px; overflow: hidden;">
                        <div style="height: 100%; background: #E24B4A; 
                                    width: {confidence*100}%;"></div>
                    </div>
                    <p style="color: #666; font-size: 12px; margin-top: 10px;">
                        Signal strength: <strong>{strength.upper()}</strong>
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.metric(
            "Current price",
            f"${price:.2f}"
        )

        # ── Feature breakdown ────────────────────────────────
        st.subheader("Today's Feature Values")

        features = result['features']
        col1, col2, col3 = st.columns(3)

        feature_names = {
            'MA_10':        ('MA 10-day', '${:.2f}'),
            'MA_50':        ('MA 50-day', '${:.2f}'),
            'MA_ratio':     ('MA ratio', '{:.4f}'),
            'Daily_Return': ('Daily return', '{:.2f}%'),
            'Volatility_10':('Volatility (10d)', '{:.3f}%'),
            'RSI':          ('RSI (14-day)', '{:.1f}'),
            'Volume_Ratio': ('Volume ratio', '{:.2f}x'),
        }

        cols = [col1, col2, col3]
        for i, (feat_key, (feat_name, fmt)) in enumerate(feature_names.items()):
            col = cols[i % 3]
            value = features[feat_key]

            # Format the value
            if fmt.startswith('$'):
                formatted = fmt.format(value)
            elif fmt.endswith('%'):
                formatted = fmt.format(value)
            else:
                formatted = fmt.format(value)

            col.metric(feat_name, formatted)

        # ── Charts section ───────────────────────────────────
        st.subheader("Historical Analysis")

        tabs = st.tabs(
            ["Close Price Trend", "Confidence Timeline",
             "Feature Importance", "Backtest"]
        )

        # Tab 1: Historical close price
        with tabs[0]:
            try:
                # Download historical data for chart
                import yfinance as yf
                df_hist = yf.download(
                    ticker_input,
                    start=(datetime.now() - timedelta(days=180)).strftime('%Y-%m-%d'),
                    progress=False
                )

                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=df_hist.index,
                    y=df_hist['Close'],
                    mode='lines',
                    name='Close Price',
                    line=dict(color='#534AB7', width=2)
                ))
                fig.update_layout(
                    title=f"{ticker_input.upper()} Close Price (Last 6 months)",
                    xaxis_title="Date",
                    yaxis_title="Price (USD)",
                    hovermode='x unified',
                    height=400
                )
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.warning(f"Could not load price history: {str(e)}")

        # Tab 2: Prediction confidence over time
        with tabs[1]:
            st.info(
                "💡 Confidence timeline would show how the model's "
                "confidence has changed over the past week. "
                "This requires caching multiple daily predictions."
            )

        # Tab 3: Feature importance
        with tabs[2]:
            feature_importance = {
                'RSI': 0.184,
                'Daily Return': 0.179,
                'MA ratio': 0.165,
                'Volatility': 0.157,
                'Volume Ratio': 0.129,
                'MA 10': 0.098,
                'MA 50': 0.087,
            }

            fig = go.Figure(data=[
                go.Bar(
                    y=list(feature_importance.keys()),
                    x=list(feature_importance.values()),
                    orientation='h',
                    marker=dict(color='#534AB7'),
                    text=[f'{v*100:.1f}%' for v in feature_importance.values()],
                    textposition='outside',
                )
            ])
            fig.update_layout(
                title="Feature Importance (Model Training)",
                xaxis_title="Importance (%)",
                height=350,
                showlegend=False
            )
            st.plotly_chart(fig, use_container_width=True)

        # Tab 4: Recent backtest
        with tabs[3]:
            try:
                backtest = backtest_recent(ticker_input, days_back=30)
                if backtest:
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Days tested", backtest['days'])
                    col2.metric("Correct predictions", backtest['correct'])
                    col3.metric("Accuracy", f"{backtest['accuracy']*100:.1f}%")

                    st.info(
                        f"Over the last {backtest['days']} trading days, "
                        f"the model was correct {backtest['correct']} times "
                        f"({backtest['accuracy']*100:.1f}% accuracy)."
                    )
            except Exception as e:
                st.warning(f"Could not run backtest: {str(e)}")

        # ── Disclaimer ───────────────────────────────────────
        st.markdown("---")
        st.warning(
            "⚠️ **Disclaimer:** This is a research tool based on historical "
            "patterns. Stock prices are inherently unpredictable. Never make "
            "financial decisions based solely on this model's output. "
            "Consult a financial advisor before trading."
        )

    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
        st.info("Try a different ticker or check your internet connection.")

else:
    # Welcome screen
    st.info(
        "👋 Enter a stock ticker above and click 'Get Prediction' to start!"
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("How it works")
        st.write("""
        1. **Data collection** — Download 120 days of OHLCV data
        2. **Feature engineering** — Calculate 7 technical indicators
        3. **Model inference** — Random Forest votes on direction
        4. **Confidence** — 200 trees determine confidence level
        5. **Prediction** — UP or DOWN with probability
        """)

    with col2:
        st.subheader("Try these tickers")
        st.write("""
        **US Equities:**
        - AAPL (Apple)
        - MSFT (Microsoft)
        - TSLA (Tesla)
        - GOOGL (Google)
        - AMZN (Amazon)
        
        **OR enter any valid stock ticker!**
        """)
