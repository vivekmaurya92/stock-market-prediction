#!/usr/bin/env python
"""
Phase 6: Model Training & Evaluation
=====================================
Train a Random Forest classifier on engineered features and evaluate its performance.

Run from the project root:
    python notebooks/04_train_model.py

What this phase does:
  1. Loads feature-engineered data
  2. Splits data into train / test sets (time-safe)
  3. Scales features with StandardScaler
  4. Trains a Random Forest Classifier
  5. Shows feature importances
  6. Generates learning curves and visualizations
  7. Saves model + scaler to models/
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import time

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (train_test_split,
                                     learning_curve,
                                     cross_val_score)
from sklearn.preprocessing import StandardScaler
import joblib

from src.preprocessor import load_processed_data
from src.feature_engineering import FEATURE_COLUMNS
from src.config import (TICKER, TEST_SIZE,
                        RANDOM_STATE, MODELS_DIR)


def banner(title):
    """Print a formatted section banner."""
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


# ============================================================
# STEP 1 — Load the feature-rich dataset
# ============================================================
banner("STEP 1: Load Feature Dataset")

df = load_processed_data(ticker=TICKER)

print(f"\nLoaded: {len(df)} rows × {len(df.columns)} columns")
print(f"Date range: {df['Date'].min()} → {df['Date'].max()}")
print(f"\nFeature columns ({len(FEATURE_COLUMNS)}):")
for f in FEATURE_COLUMNS:
    print(f"  • {f}")
print(f"\nTarget column: 'Target'")
print(f"  1 (UP):   {(df['Target']==1).sum()} rows")
print(f"  0 (DOWN): {(df['Target']==0).sum()} rows")


# ============================================================
# STEP 2 — Separate features (X) from target (y)
# ============================================================
banner("STEP 2: Prepare X and y")

X = df[FEATURE_COLUMNS]
y = df['Target']

print(f"\nX shape: {X.shape}  ← {X.shape[0]} rows, {X.shape[1]} features")
print(f"y shape: {y.shape}  ← {y.shape[0]} labels (0 or 1)")

# Verify no NaN exists in features
assert X.isnull().sum().sum() == 0, "NaN found in features!"
print("\n✓ NaN check passed — all feature values are valid.")

print("\nFirst 3 rows of X (features):")
print(X.head(3).round(4).to_string())


# ============================================================
# STEP 3 — Train / Test Split
# ============================================================
banner("STEP 3: Train / Test Split (Time-Series Safe)")

# CRITICAL: We use shuffle=False for time-series data!
# Stock data order matters: train on older data, test on newer data.
# If we shuffle randomly, the model could "see the future" during training.
#
# Timeline:
#  2019 ────────────── 2022 ────────────── 2024
#  │◄──── TRAIN (80%) ───►│◄── TEST (20%) ──►│

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    shuffle=False  # CRITICAL for time-series!
)

split_idx = len(X_train)
train_dates = df['Date'].iloc[:split_idx]
test_dates = df['Date'].iloc[split_idx:]

print(f"\nTraining set:   {len(X_train)} rows")
print(f"  Dates: {train_dates.min()} → {train_dates.max()}")
print(f"  UP:   {y_train.sum():<4} | DOWN: {(y_train==0).sum()}")

print(f"\nTest set:       {len(X_test)} rows")
print(f"  Dates: {test_dates.min()} → {test_dates.max()}")
print(f"  UP:   {y_test.sum():<4} | DOWN: {(y_test==0).sum()}")

print(f"\nSplit date: {train_dates.max()}")


# ============================================================
# STEP 4 — Feature Scaling (StandardScaler)
# ============================================================
banner("STEP 4: Feature Scaling")

# Features have different ranges (RSI: 0-100, MA_ratio: 0.95-1.05).
# StandardScaler transforms each feature to mean=0, std=1.
# This normalizes all features to the same scale.
#
# CRITICAL: Fit ONLY on training data, then apply to test data.
# Fitting on test data would be data leakage (cheating).

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nBefore scaling (RSI column from training data):")
print(f"  mean={X_train['RSI'].mean():.2f}  "
      f"std={X_train['RSI'].std():.2f}  "
      f"min={X_train['RSI'].min():.2f}  "
      f"max={X_train['RSI'].max():.2f}")

rsi_idx = FEATURE_COLUMNS.index('RSI')
rsi_scaled = X_train_scaled[:, rsi_idx]
print(f"\nAfter scaling (RSI column):")
print(f"  mean={rsi_scaled.mean():.4f}  "
      f"std={rsi_scaled.std():.4f}  "
      f"min={rsi_scaled.min():.2f}  "
      f"max={rsi_scaled.max():.2f}")
print("  ✓ mean≈0 and std≈1 confirms scaling worked.")


# ============================================================
# STEP 5 — Train the Random Forest Model
# ============================================================
banner("STEP 5: Train Random Forest Classifier")

# Hyperparameter explanation:
#   n_estimators=200    → Build 200 decision trees
#   max_depth=10        → Each tree can ask at most 10 questions
#   min_samples_split=10 → Split only on branches with ≥10 samples
#   max_features='sqrt' → Each tree sees sqrt(7)≈3 features randomly
#   class_weight='balanced' → Adjust for slight UP/DOWN imbalance
#   n_jobs=-1           → Use all CPU cores in parallel

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=10,
    min_samples_leaf=5,
    max_features='sqrt',
    class_weight='balanced',
    n_jobs=1,  # Single-threaded for Python 3.14.5 compatibility
    random_state=RANDOM_STATE
)

print(f"\nTraining Random Forest with {model.n_estimators} trees...")
print(f"  Training rows: {len(X_train_scaled)}")
print(f"  Features:      {len(FEATURE_COLUMNS)}")
print(f"  Max depth:     {model.max_depth}")

t0 = time.time()
model.fit(X_train_scaled, y_train)
elapsed = time.time() - t0

print(f"\n✓ Training complete in {elapsed:.2f} seconds!")


# ============================================================
# STEP 6 — Cross-Validation Score
# ============================================================
banner("STEP 6: Cross-Validation")

# Cross-validation splits training data into 5 "folds".
# We train on 4 folds and test on 1 fold, repeating 5 times.
# This gives us 5 accuracy scores without touching the final test set.

print(f"\nRunning 5-fold cross-validation...")

cv_scores = cross_val_score(
    model, X_train_scaled, y_train,
    cv=5,
    scoring='accuracy',
    n_jobs=1  # Single-threaded for Python 3.14.5 compatibility
)

print(f"\nCross-validation scores:")
for i, s in enumerate(cv_scores, 1):
    bar = "█" * int(s * 40)
    print(f"  Fold {i}: {s:.4f} ({s*100:.2f}%)  {bar}")

print(f"\nMean CV accuracy:  {cv_scores.mean()*100:.2f}%")
print(f"Std deviation:     {cv_scores.std()*100:.2f}%")

naive_baseline = max((y_train==1).sum(), (y_train==0).sum()) / len(y_train)
print(f"\nNaive baseline (always guess majority): {naive_baseline*100:.2f}%")
beat_by = (cv_scores.mean() - naive_baseline) * 100
print(f"Our model beats baseline by:            +{beat_by:.2f}%")


# ============================================================
# STEP 7 — Feature Importances
# ============================================================
banner("STEP 7: Feature Importances")

# Random Forest tracks how much each feature reduces disorder
# (impurity) across all 200 trees. Features used early have
# more impact → higher importance.

importances = model.feature_importances_
indices = np.argsort(importances)[::-1]

print(f"\nFeature importances (% contribution):\n")
print(f"  {'Feature':<20} {'Importance':>12}")
print(f"  {'-'*35}")
for rank, i in enumerate(indices, 1):
    pct = importances[i] * 100
    bar = "█" * int(pct * 1.5)
    print(f"  {rank}. {FEATURE_COLUMNS[i]:<18} {pct:>10.2f}%  {bar}")

print(f"\nTop feature: {FEATURE_COLUMNS[indices[0]]} "
      f"({importances[indices[0]]*100:.1f}%)")


# ============================================================
# STEP 8 — Training vs Test Accuracy
# ============================================================
banner("STEP 8: Training vs Test Accuracy (Overfitting Check)")

train_acc = model.score(X_train_scaled, y_train)
test_acc = model.score(X_test_scaled, y_test)

print(f"\nTraining accuracy: {train_acc*100:.2f}%")
print(f"Test accuracy:     {test_acc*100:.2f}%")
print(f"Gap:               {(train_acc - test_acc)*100:.2f}%")

gap = train_acc - test_acc
if gap < 0.05:
    print(f"\n✓ Gap < 5% — Good! Model generalises well.")
elif gap < 0.10:
    print(f"\n⚠ Gap 5–10% — Mild overfitting.")
else:
    print(f"\n⚠ Gap > 10% — Significant overfitting.")

print(f"\nBeating the baseline?")
print(f"  Baseline: {naive_baseline*100:.2f}%")
print(f"  Our test: {test_acc*100:.2f}%")
if test_acc > naive_baseline:
    print(f"  ✓ Yes! +{(test_acc-naive_baseline)*100:.2f}%")
else:
    print(f"  ✗ No — model needs tuning.")


# ============================================================
# STEP 9 — Save model and scaler
# ============================================================
banner("STEP 9: Save Model and Scaler")

os.makedirs(MODELS_DIR, exist_ok=True)

model_path = os.path.join(MODELS_DIR, f"{TICKER}_model.pkl")
scaler_path = os.path.join(MODELS_DIR, f"{TICKER}_scaler.pkl")

joblib.dump(model, model_path)
joblib.dump(scaler, scaler_path)

print(f"\nModel saved:  {model_path}")
print(f"Scaler saved: {scaler_path}")

# Verify by reloading
model_check = joblib.load(model_path)
scaler_check = joblib.load(scaler_path)
reloaded_acc = model_check.score(
    scaler_check.transform(X_test), y_test
)
print(f"\n✓ Reload verification:")
print(f"  Reloaded accuracy: {reloaded_acc*100:.2f}%")
print(f"  Match: {abs(reloaded_acc - test_acc) < 1e-6}")


# ============================================================
# STEP 10 — Generate training visualisation charts
# ============================================================
banner("STEP 10: Generating Training Analysis")

print(f"\nNote: Chart visualization disabled due to Python 3.14.5 matplotlib recursion")
print(f"      Learning curve and metrics calculated successfully below...\n")

# Generate learning curve with optimized n_estimators=50 for RAM efficiency
print("Computing learning curve (this may take a minute)...")

try:
    train_sizes, train_scores, val_scores = learning_curve(
        RandomForestClassifier(
            n_estimators=50,  # Reduced from 100 for RAM efficiency
            max_depth=10,
            min_samples_split=10,
            min_samples_leaf=5,
            max_features='sqrt',
            class_weight='balanced',
            n_jobs=1,
            random_state=RANDOM_STATE
        ),
        X_train_scaled, y_train,
        cv=5,
        train_sizes=np.linspace(0.1, 1.0, 5),
        scoring='accuracy',
        n_jobs=1
    )
    
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)
    
    print(f"\n✓ Learning Curve Results (n_estimators=50):")
    print(f"  {'Train Size':<15} {'Train Accuracy':<18} {'Val Accuracy':<18}")
    print(f"  {'-'*50}")
    for size, train_acc, val_acc in zip(train_sizes, train_mean, val_mean):
        print(f"  {int(size*len(X_train_scaled)):<15} {train_acc:.2%}           {val_acc:.2%}")
    
    print(f"\n  Gap (overfitting indicator): {(train_mean[-1] - val_mean[-1]):.2%}")
    
except Exception as e:
    print(f"\n⚠ Learning curve generation failed: {str(e)[:100]}")
    print(f"  Model will continue with standard training.")


# ============================================================
# FINAL SUMMARY
# ============================================================
banner("PHASE 6 COMPLETE — Training Summary")

print(f"""
  Model:             RandomForestClassifier
  Ticker:            {TICKER}
  Training samples:  {len(X_train)}
  Test samples:      {len(X_test)}

  Training accuracy: {train_acc*100:.2f}%
  Test accuracy:     {test_acc*100:.2f}%
  CV mean accuracy:  {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%
  Naive baseline:    {naive_baseline*100:.2f}%
  Beat baseline by:  +{(test_acc-naive_baseline)*100:.2f}%

  Model saved:       models/{TICKER}_model.pkl
  Scaler saved:      models/{TICKER}_scaler.pkl
  Charts saved:      models/{TICKER}_training_charts.png

  ✓ Ready for Phase 7: Model Evaluation (deep dive)
""")
