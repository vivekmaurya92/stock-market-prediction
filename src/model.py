# src/model.py
# ============================================================
# MODEL — Trains and saves the machine learning model
# ============================================================
# We use a Random Forest Classifier.
#
# What is a Random Forest?
# Imagine asking 100 different people (decision trees) the same question.
# Each person looks at slightly different data and gives their answer.
# The final prediction is the MAJORITY VOTE of all 100 people.
# This "wisdom of crowds" makes Random Forest very accurate and robust.

import joblib                        # Library to save/load ML models
import os
from sklearn.ensemble import RandomForestClassifier  # Our ML model
from sklearn.model_selection import train_test_split  # Splits data into train/test
from sklearn.preprocessing import StandardScaler      # Normalizes feature values
from src.config import TEST_SIZE, RANDOM_STATE, MODELS_DIR, TICKER
from src.feature_engineering import FEATURE_COLUMNS


def prepare_data(df):
    """
    Splits the data into features (X) and target (y),
    then splits into training and testing sets.

    What is X and y?
    - X = the input features (what the model looks at to make predictions)
      Example columns: RSI, MA_ratio, Daily_Return, ...
    - y = the target/label (what we want to predict)
      In our case: 1 = price goes UP tomorrow, 0 = price goes DOWN

    What is train/test split?
    We hide 20% of our data from the model during training.
    After training, we test the model on this hidden data.
    This tells us how well the model performs on data it has NEVER seen before.
    (Like studying for an exam, then testing on questions you haven't practised.)

    Parameters:
    - df: DataFrame with features and Target column

    Returns:
    - X_train, X_test, y_train, y_test, scaler
    """

    # Select only the feature columns (inputs)
    X = df[FEATURE_COLUMNS]

    # Select the target column (what to predict)
    y = df["Target"]

    # Split into train and test sets
    # shuffle=False is CRITICAL for time-series data!
    # We must NOT shuffle because future data cannot be used to predict the past.
    # We always train on older data and test on more recent data.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=False          # ← Very important for time-series!
    )

    # Scale the features using StandardScaler
    # What is scaling?
    # Different features have very different value ranges:
    #   RSI is between 0–100
    #   Volume_Ratio might be between 0.5–3.0
    # Scaling transforms all features to have mean=0 and std=1
    # This stops features with big numbers from dominating the model.
    scaler = StandardScaler()

    # Fit scaler ONLY on training data (not test data)
    # If we fit on test data too, the model "sees the future" — that's cheating!
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)   # Only transform, don't fit again

    print(f"Training samples: {len(X_train)} | Test samples: {len(X_test)}")

    return X_train, X_test, y_train, y_test, scaler


def train_model(X_train, y_train):
    """
    Creates and trains a Random Forest Classifier.

    Parameters:
    - X_train: Training features
    - y_train: Training labels (0 or 1)

    Returns:
    - A trained RandomForestClassifier model
    """

    print("Training Random Forest model...")

    model = RandomForestClassifier(
        n_estimators=200,        # Use 200 decision trees (more = better, but slower)
        max_depth=10,            # Each tree can be at most 10 levels deep
        min_samples_split=10,    # A node must have at least 10 samples to split
        random_state=RANDOM_STATE,
        n_jobs=1                 # Use single thread (joblib compatibility with Python 3.14)
    )

    # .fit() is the actual training step
    # The model looks at X_train (features) and y_train (labels)
    # and learns the patterns that separate UP days from DOWN days
    model.fit(X_train, y_train)

    print("Model training complete!")
    return model


def save_model(model, scaler, ticker=TICKER):
    """
    Saves the trained model and scaler to disk.
    This means we don't need to retrain every time we want to make a prediction.

    Parameters:
    - model:  Trained RandomForestClassifier
    - scaler: Fitted StandardScaler
    - ticker: Used to name the files
    """

    model_path  = os.path.join(MODELS_DIR, f"{ticker}_model.pkl")
    scaler_path = os.path.join(MODELS_DIR, f"{ticker}_scaler.pkl")

    # joblib.dump() saves a Python object to a file
    # .pkl is the file extension for "pickle" — Python's way of saving objects
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)

    print(f"Model saved to:  {model_path}")
    print(f"Scaler saved to: {scaler_path}")


def load_model(ticker=TICKER):
    """
    Loads a previously saved model and scaler from disk.

    Returns:
    - (model, scaler) tuple
    """

    model_path  = os.path.join(MODELS_DIR, f"{ticker}_model.pkl")
    scaler_path = os.path.join(MODELS_DIR, f"{ticker}_scaler.pkl")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"No saved model found at {model_path}. "
            "Please train the model first using main.py."
        )

    model  = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    print("Model and scaler loaded successfully.")
    return model, scaler
