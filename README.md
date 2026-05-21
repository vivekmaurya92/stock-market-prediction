# Stock Market Return Prediction

An end-to-end machine learning project that predicts whether a stock price will go **UP** or **DOWN** the next trading day.

## Tech Stack
- **Python 3.14**
- **Data Processing**: Pandas, NumPy
- **Machine Learning**: Scikit-learn (Random Forest Classifier)
- **Data Source**: yfinance
- **Visualization**: Matplotlib, Seaborn, Plotly
- **Web App**: Streamlit

## Project Structure

```
stock-market-prediction/
├── data/                      # Data storage
│   ├── raw/                   # Raw downloaded data
│   └── processed/             # Cleaned, feature-engineered data
├── src/                       # Core project modules
│   ├── __init__.py
│   ├── config.py              # Central configuration (settings, paths, parameters)
│   ├── data_loader.py         # Downloads data from Yahoo Finance
│   ├── preprocessor.py        # Cleans data and creates target labels
│   ├── feature_engineering.py # Creates technical indicators (MA, RSI, etc.)
│   ├── model.py               # Random Forest training and evaluation
│   └── predictor.py           # Makes predictions and evaluates performance
├── models/                    # Saved trained models & scalers
├── notebooks/                 # Jupyter notebooks for exploration
├── tests/                     # Unit tests
├── app/                       # Streamlit web app (future)
├── main.py                    # Entry point - runs full pipeline
├── requirements.txt           # Project dependencies
└── README.md                  # This file
```

## Installation

### 1. Clone or Download the Project
```bash
cd stock-market-prediction
```

### 2. Create a Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate  # On macOS/Linux
# or
venv\Scripts\activate     # On Windows
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

## Usage

### Run the Full Pipeline
This downloads data, trains the model, and makes a prediction:

```bash
python main.py
```

### What Happens
1. **Downloads** 5 years of historical AAPL stock data
2. **Cleans** the data (removes missing values, sorts by date)
3. **Creates labels** (1 = UP, 0 = DOWN for each day)
4. **Engineers features** (moving averages, RSI, volatility, etc.)
5. **Splits** data into 80% training, 20% testing
6. **Trains** a Random Forest model on historical patterns
7. **Evaluates** accuracy on unseen test data
8. **Predicts** whether the stock will go UP or DOWN tomorrow

### Example Output
```
===== MODEL EVALUATION =====
Accuracy: 54.23%

Classification Report:
              precision    recall  f1-score   support
     DOWN(0)       0.52      0.48      0.50       253
       UP(1)       0.55      0.59      0.57       268
   accuracy                           0.54       521

Prediction: UP
Confidence: 62.4%
Model Accuracy: 54.23%
```

## How It Works

### 1. Data Collection (`data_loader.py`)
- Downloads historical stock data from **Yahoo Finance**
- Includes: Open, High, Low, Close, Volume for each trading day
- Saves as CSV to avoid re-downloading

### 2. Data Cleaning (`preprocessor.py`)
- Removes rows with missing values
- Sorts by date (time-series order matters!)
- Creates **Target column**: 1 if tomorrow's close > today's close, else 0

### 3. Feature Engineering (`feature_engineering.py`)
Technical indicators that help the model recognize patterns:
- **Moving Averages (MA-10, MA-50)**: Smoothed trend lines
- **MA Ratio**: Short MA / Long MA (momentum indicator)
- **Daily Return**: Day-to-day percentage change
- **Volatility**: Standard deviation of returns (risk measure)
- **RSI**: Relative Strength Index (overbought/oversold indicator)
- **Volume Ratio**: Today's volume vs 20-day average

### 4. Model Training (`model.py`)
- **Algorithm**: Random Forest (ensemble of 200 decision trees)
- **Train/Test Split**: 80/20, without shuffling (respects time order)
- **Scaling**: StandardScaler normalizes features
- **Saving**: Model and scaler pickled for later predictions

### 5. Evaluation (`predictor.py`)
- **Accuracy**: % of correct predictions
- **Precision/Recall**: How often each class is predicted correctly
- **Confusion Matrix**: Breakdown of correct/incorrect predictions

## Configuration

Edit `src/config.py` to customize:

```python
TICKER = "AAPL"              # Change to any stock symbol (TSLA, GOOGL, MSFT, etc.)
START_DATE = "2019-01-01"    # Training data start date
END_DATE = "2024-01-01"      # Training data end date
TEST_SIZE = 0.2              # 20% of data for testing
MA_SHORT = 10                # Short moving average window (days)
MA_LONG = 50                 # Long moving average window (days)
RSI_PERIOD = 14              # RSI calculation period
```

## Expected Results

- **Baseline Accuracy**: ~50% (coin flip) if model is useless
- **Realistic Range**: 52-58% on daily stock predictions
- **Note**: Stock market prediction is inherently difficult; even professional traders rarely beat 55% accuracy consistently

## Limitations & Disclaimers

⚠️ **Important**: This model is for **educational purposes only**

- Stock price movement depends on many external factors (news, geopolitics, earnings) not in the model
- Past performance ≠ future results
- No guarantee of profitability or accuracy
- Always do your own research before trading
- Use only with money you can afford to lose

## Future Improvements

- [ ] Add LSTM/Transformer models (deep learning)
- [ ] Include news sentiment analysis
- [ ] Build Streamlit web interface
- [ ] Add hyperparameter tuning (GridSearchCV)
- [ ] Multi-stock portfolio predictions
- [ ] Real-time prediction API
- [ ] Backtesting framework

## File Descriptions

| File | Purpose |
|------|---------|
| `config.py` | Central settings hub - change here to customize project |
| `data_loader.py` | Downloads stock data from Yahoo Finance |
| `preprocessor.py` | Cleans raw data, creates UP/DOWN labels |
| `feature_engineering.py` | Calculates technical indicators (MA, RSI, etc.) |
| `model.py` | Random Forest training and model persistence |
| `predictor.py` | Model evaluation and prediction inference |
| `main.py` | Orchestrates the entire pipeline |

## Requirements

See `requirements.txt` for exact versions. Key packages:
- pandas 3.0+
- numpy 2.4+
- scikit-learn 1.3+
- yfinance 0.2+
- matplotlib, seaborn, plotly

## License

This project is open source and available for educational use.

---

**Happy predicting! 📈**
