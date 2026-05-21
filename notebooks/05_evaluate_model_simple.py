#!/usr/bin/env python
"""
Phase 7: Model Evaluation (Simplified - No Matplotlib)
======================================================
Evaluate trained Random Forest model performance.

Run from the project root:
    python notebooks/05_evaluate_model_simple.py
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    precision_score, recall_score, f1_score, roc_auc_score
)

from src.config import TICKER, DATA_PROCESSED_DIR
from src.model import prepare_data
import joblib


def banner(title):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


# ============================================================
# STEP 1: Load processed data
# ============================================================
banner("STEP 1: Load Feature Data")

data_path = os.path.join(DATA_PROCESSED_DIR, f'{TICKER}_processed.csv')
df = pd.read_csv(data_path)
print(f"\nLoaded {len(df)} rows from {data_path}")
print(f"Columns: {list(df.columns)}")


# ============================================================
# STEP 2: Prepare data
# ============================================================
banner("STEP 2: Prepare Training Data")

X_train, X_test, y_train, y_test, scaler = prepare_data(df)

print(f"\nTrain set: {len(X_train)} samples")
print(f"Test set: {len(X_test)} samples")
print(f"Features: {X_train.shape[1]}")


# ============================================================
# STEP 3: Load trained model and scaler
# ============================================================
banner("STEP 3: Load Trained Model")

model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                         'models', f'{TICKER}_model.pkl')
try:
    model = joblib.load(model_path)
    print(f"\n✓ Model loaded: {model}")
    print(f"  Number of trees: {model.n_estimators}")
    print(f"  Max depth: {model.max_depth}")
    print(f"  Features used: {model.n_features_in_}")
except Exception as e:
    print(f"\n✗ Error loading model: {e}")
    sys.exit(1)


# ============================================================
# STEP 4: Generate predictions
# ============================================================
banner("STEP 4: Generate Predictions")

try:
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # Get probability predictions for ROC-AUC
    y_pred_proba_test = model.predict_proba(X_test)[:, 1]
    
    print(f"\n✓ Predictions generated")
    print(f"  Training predictions: {len(y_pred_train)}")
    print(f"  Test predictions: {len(y_pred_test)}")
    print(f"  Probability predictions: {len(y_pred_proba_test)}")
    
except Exception as e:
    print(f"\n✗ Error generating predictions: {e}")
    sys.exit(1)


# ============================================================
# STEP 5: Evaluate model
# ============================================================
banner("STEP 5: Model Evaluation Metrics")

accuracy = accuracy_score(y_test, y_pred_test)
precision = precision_score(y_test, y_pred_test, zero_division=0)
recall = recall_score(y_test, y_pred_test, zero_division=0)
f1 = f1_score(y_test, y_pred_test, zero_division=0)

try:
    roc_auc = roc_auc_score(y_test, y_pred_proba_test)
except Exception as e:
    roc_auc = None

print(f"""
Test Set Performance:
  Accuracy:  {accuracy:.4f} ({100*accuracy:.2f}%)
  Precision: {precision:.4f} ({100*precision:.2f}%)
  Recall:    {recall:.4f} ({100*recall:.2f}%)
  F1 Score:  {f1:.4f}
""")

if roc_auc:
    print(f"  ROC-AUC:   {roc_auc:.4f}")


# ============================================================
# STEP 6: Confusion Matrix
# ============================================================
banner("STEP 6: Confusion Matrix Analysis")

cm = confusion_matrix(y_test, y_pred_test)
tn, fp, fn, tp = cm.ravel()

print(f"""
Confusion Matrix (Test Set):
                 Predicted
               DOWN    UP
  Actual DOWN   {tn:3d}   {fp:3d}   (True Negatives + False Positives)
        UP      {fn:3d}   {tp:3d}   (False Negatives + True Positives)

Interpretation:
  True Positives (TP):   {tp:3d}  (Correctly predicted UP)
  True Negatives (TN):   {tn:3d}  (Correctly predicted DOWN)
  False Positives (FP):  {fp:3d}  (Predicted UP, actually DOWN)
  False Negatives (FN):  {fn:3d}  (Predicted DOWN, actually UP)
  
  Specificity (TN/(TN+FP)): {tn/(tn+fp):.2%}
  Sensitivity (TP/(TP+FN)): {tp/(tp+fn):.2%}
""")


# ============================================================
# STEP 7: Classification Report
# ============================================================
banner("STEP 7: Detailed Classification Report")

report = classification_report(y_test, y_pred_test, 
                               target_names=['DOWN (0)', 'UP (1)'])
print("\n" + report)


# ============================================================
# STEP 8: Feature Importance
# ============================================================
banner("STEP 8: Feature Importance")

feature_names = ['MA_10', 'MA_50', 'MA_ratio', 'Daily_Return', 'Volatility_10', 'RSI', 'Volume_Ratio']
importances = model.feature_importances_

feature_importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances,
    'Percentage': 100 * importances / importances.sum()
}).sort_values('Importance', ascending=False)

print("\nFeature Importance Ranking:")
print("-" * 50)
for idx, row in feature_importance_df.iterrows():
    print(f"  {row['Feature']:15s} {row['Percentage']:5.2f}%  {'█' * int(row['Percentage']/2)}")


# ============================================================
# STEP 9: Sample Predictions
# ============================================================
banner("STEP 9: Sample Test Predictions")

sample_indices = np.random.choice(len(y_test), 15, replace=False)

print(f"\nSample predictions (15 random test samples):")
print("-" * 70)
print(f"{'Index':<8} {'Actual':<10} {'Predicted':<12} {'Confidence':<15}")
print("-" * 70)

for idx in sorted(sample_indices):
    actual = "UP" if y_test.iloc[idx] == 1 else "DOWN"
    pred = "UP" if y_pred_test[idx] == 1 else "DOWN"
    confidence = y_pred_proba_test[idx] if y_pred_test[idx] == 1 else (1 - y_pred_proba_test[idx])
    
    match = "✓" if y_test.iloc[idx] == y_pred_test[idx] else "✗"
    print(f"{idx:<8} {actual:<10} {pred:<12} {confidence*100:5.2f}%     {match}")


# ============================================================
# STEP 10: Training vs Test Analysis
# ============================================================
banner("STEP 10: Training vs Test Accuracy")

train_accuracy = accuracy_score(y_train, y_pred_train)
test_accuracy = accuracy_score(y_test, y_pred_test)
gap = train_accuracy - test_accuracy

print(f"""
Accuracy Comparison:
  Training: {train_accuracy:.4f} ({100*train_accuracy:.2f}%)
  Test:     {test_accuracy:.4f} ({100*test_accuracy:.2f}%)
  Gap:      {gap:.4f} ({100*gap:.2f}%)

Interpretation:
""")

if gap < 0.05:
    print("  ✓ Low gap (<5%) → Good generalization, no significant overfitting")
elif gap < 0.15:
    print("  ⚠ Moderate gap (5-15%) → Some overfitting, but acceptable")
else:
    print("  ✗ High gap (>15%) → Significant overfitting, model may not generalize")


# ============================================================
# STEP 11: Baseline Comparison
# ============================================================
banner("STEP 11: Baseline Comparison")

# Majority class baseline
majority_class = 1 if (y_test == 1).sum() > (y_test == 0).sum() else 0
baseline_accuracy = (y_test == majority_class).mean()

print(f"""
Baseline (Always Guess Majority):
  Majority class: {'UP' if majority_class == 1 else 'DOWN'} ({100*(y_test == majority_class).mean():.2f}%)
  Baseline accuracy: {baseline_accuracy:.4f} ({100*baseline_accuracy:.2f}%)

Model vs Baseline:
  Model accuracy: {test_accuracy:.4f} ({100*test_accuracy:.2f}%)
  Difference:     {test_accuracy - baseline_accuracy:+.4f} ({100*(test_accuracy - baseline_accuracy):+.2f}%)
""")

if test_accuracy > baseline_accuracy:
    print(f"  ✓ Model BEATS baseline by {100*(test_accuracy - baseline_accuracy):.2f}%")
else:
    print(f"  ✗ Model underperforms baseline by {100*(baseline_accuracy - test_accuracy):.2f}%")


# ============================================================
# FINAL SUMMARY
# ============================================================
banner("PHASE 7 COMPLETE — Evaluation Summary")

print(f"""
Model Performance Summary:
  • Accuracy:    {100*accuracy:.2f}% (compared to {100*baseline_accuracy:.2f}% baseline)
  • Precision:   {100*precision:.2f}%
  • Recall:      {100*recall:.2f}%
  • F1 Score:    {f1:.4f}
  • Training/Test gap: {100*gap:.2f}%

Key Insights:
  • Model uses 7 technical indicators (MA, RSI, Volume Ratio, etc.)
  • Top feature: {feature_importance_df.iloc[0]['Feature']} ({feature_importance_df.iloc[0]['Percentage']:.2f}%)
  • Dataset: {len(df)} trading days (2019-2024)
  • Training set: {len(X_train)} samples
  • Test set: {len(X_test)} samples

Next Steps:
  1. Consider feature engineering improvements (add sentiment, macro indicators)
  2. Try ensemble methods (Gradient Boosting, XGBoost, Stacking)
  3. Tune hyperparameters with GridSearchCV
  4. Add risk management layer (position sizing, stop-loss)
  5. Backtest with realistic trading costs
""")
