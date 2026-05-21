# main.py
# ============================================================
# MAIN PIPELINE — Runs the full project from start to finish
# ============================================================
# This is the entry point of the project.
# When you type "python main.py" in the terminal, this file runs.
# It calls each module in the correct order, like a recipe.
#
# Pipeline:
#   1. Download data
#   2. Clean data
#   3. Create target column
#   4. Build features
#   5. Train model
#   6. Evaluate model
#   7. Make a prediction for tomorrow

from src.data_loader import download_stock_data, save_raw_data
from src.preprocessor import clean_data, create_target_column, save_processed_data
from src.feature_engineering import build_features, FEATURE_COLUMNS
from src.model import prepare_data, train_model, save_model
from src.predictor import evaluate_model, predict_next_day
from src.config import TICKER


def run_pipeline():
    """
    Runs the complete machine learning pipeline step by step.
    """

    print("=" * 55)
    print("  STOCK MARKET RETURN PREDICTION — PIPELINE START")
    print("=" * 55)

    # ── Step 1: Download raw data ────────────────────────────
    print("\n[Step 1/6] Downloading stock data...")
    df_raw = download_stock_data()
    save_raw_data(df_raw)

    # ── Step 2: Clean data ───────────────────────────────────
    print("\n[Step 2/6] Cleaning data...")
    df_clean = clean_data(df_raw)

    # ── Step 3: Create target column ────────────────────────
    print("\n[Step 3/6] Creating target (UP/DOWN labels)...")
    df_labeled = create_target_column(df_clean)
    save_processed_data(df_labeled)

    # ── Step 4: Feature engineering ─────────────────────────
    print("\n[Step 4/6] Engineering features...")
    df_features = build_features(df_labeled)

    # ── Step 5: Prepare data and train model ─────────────────
    print("\n[Step 5/6] Training the model...")
    X_train, X_test, y_train, y_test, scaler = prepare_data(df_features)
    model = train_model(X_train, y_train)
    save_model(model, scaler)

    # ── Step 6: Evaluate model ───────────────────────────────
    print("\n[Step 6/6] Evaluating model performance...")
    results = evaluate_model(model, X_test, y_test)

    # ── Bonus: Predict tomorrow ──────────────────────────────
    print("\n[Bonus] Making prediction for the next trading day...")

    # Use the most recent row of data as today's features
    latest_row = df_features[FEATURE_COLUMNS].iloc[-1].values
    # .iloc[-1] selects the last row (most recent date)
    # .values converts it to a numpy array

    prediction, confidence, signal = predict_next_day(model, scaler, latest_row)

    print("\n" + "=" * 55)
    print(f"  PREDICTION FOR {TICKER}: {signal}")
    print(f"  Confidence: {confidence * 100:.1f}%")
    print(f"  Model Accuracy: {results['accuracy'] * 100:.2f}%")
    print("=" * 55)


# This block only runs when you execute this file directly
# (not when another file imports from it)
if __name__ == "__main__":
    run_pipeline()
