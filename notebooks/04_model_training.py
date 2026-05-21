#!/usr/bin/env python
"""
Phase 6: Model Training & Evaluation
=====================================
Train Random Forest classifier and evaluate performance on hold-out test set.

Sections:
  1. Load feature-engineered data
  2. Prepare data (features, targets, train/test split)
  3. Feature scaling (StandardScaler)
  4. Train Random Forest classifier
  5. Generate predictions on test set
  6. Evaluate model performance
  7. Feature importance analysis
  8. Visualize results (confusion matrix, feature importance)
  9. Save model and scaler for production use

Output:
  - Console: Model accuracy, precision, recall, confusion matrix
  - Charts: 2-panel visualization (confusion matrix + feature importance)
  - Files: models/AAPL_model.pkl, models/AAPL_scaler.pkl
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report)
import joblib

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.config import (RANDOM_STATE, TEST_SIZE, 
                        DATA_PROCESSED_DIR, MODELS_DIR, TICKER)
from src.feature_engineering import FEATURE_COLUMNS

# ============================================================
#  STEP 1: Load Feature-Engineered Data
# ============================================================
print("\n" + "="*60)
print("  STEP 1: Load Feature-Engineered Data")
print("="*60)

processed_file = os.path.join(DATA_PROCESSED_DIR, f'{TICKER}_processed.csv')
df = pd.read_csv(processed_file)

print(f"\nLoaded: {processed_file}")
print(f"  Rows: {len(df)}")
print(f"  Columns: {len(df.columns)}")
print(f"  Date range: {df['Date'].min()} to {df['Date'].max()}")

# Verify all features present
missing_features = [f for f in FEATURE_COLUMNS if f not in df.columns]
if missing_features:
    raise ValueError(f"Missing features: {missing_features}")
print(f"\n  All {len(FEATURE_COLUMNS)} features present ✓")

# Check target column
if 'Target' not in df.columns:
    raise ValueError("Target column missing!")
print(f"  Target column present ✓")

# ============================================================
#  STEP 2: Prepare Data (Features, Targets, Train/Test Split)
# ============================================================
print("\n" + "="*60)
print("  STEP 2: Prepare Data (Features & Targets)")
print("="*60)

X = df[FEATURE_COLUMNS].values
y = df['Target'].values

print(f"\nFeatures (X):")
print(f"  Shape: {X.shape}")
print(f"  Min: {X.min():.4f}, Max: {X.max():.4f}, Mean: {X.mean():.4f}")

print(f"\nTarget (y):")
print(f"  Shape: {y.shape}")
print(f"  Classes: {np.unique(y)}")
print(f"  Class 0 (DOWN): {(y == 0).sum()} ({100*(y==0).sum()/len(y):.1f}%)")
print(f"  Class 1 (UP): {(y == 1).sum()} ({100*(y==1).sum()/len(y):.1f}%)")

# Train/test split (preserve time-series order with shuffle=False)
print(f"\nTrain/Test Split (shuffle=False to preserve time order):")
print(f"  Train size: {100*(1-TEST_SIZE):.0f}% ({int(len(X)*(1-TEST_SIZE))} samples)")
print(f"  Test size: {100*TEST_SIZE:.0f}% ({int(len(X)*TEST_SIZE)} samples)")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=False
)

print(f"\nTrain set: {len(X_train)} samples")
print(f"  UP: {(y_train == 1).sum()} ({100*(y_train==1).sum()/len(y_train):.1f}%)")
print(f"  DOWN: {(y_train == 0).sum()} ({100*(y_train==0).sum()/len(y_train):.1f}%)")

print(f"\nTest set: {len(X_test)} samples")
print(f"  UP: {(y_test == 1).sum()} ({100*(y_test==1).sum()/len(y_test):.1f}%)")
print(f"  DOWN: {(y_test == 0).sum()} ({100*(y_test==0).sum()/len(y_test):.1f}%)")

# ============================================================
#  STEP 3: Feature Scaling (StandardScaler)
# ============================================================
print("\n" + "="*60)
print("  STEP 3: Feature Scaling (StandardScaler)")
print("="*60)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nScaler fitted on train data only (no data leakage)")
print(f"  Train mean: {X_train_scaled.mean():.6f}")
print(f"  Train std: {X_train_scaled.std():.6f}")
print(f"  Test mean: {X_test_scaled.mean():.6f} (slight shift OK)")
print(f"  Test std: {X_test_scaled.std():.6f}")

# ============================================================
#  STEP 4: Train Random Forest Classifier
# ============================================================
print("\n" + "="*60)
print("  STEP 4: Train Random Forest Classifier")
print("="*60)

print(f"\nModel hyperparameters:")
print(f"  Algorithm: Random Forest")
print(f"  n_estimators: 200")
print(f"  max_depth: 10")
print(f"  min_samples_split: 10")
print(f"  random_state: {RANDOM_STATE}")
print(f"  n_jobs: 1 (single-threaded for Python 3.14.5 compatibility)")

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=10,
    random_state=RANDOM_STATE,
    n_jobs=1
)

print(f"\nTraining on {len(X_train_scaled)} samples...")
model.fit(X_train_scaled, y_train)
print(f"Training complete ✓")

# ============================================================
#  STEP 5: Generate Predictions
# ============================================================
print("\n" + "="*60)
print("  STEP 5: Generate Predictions")
print("="*60)

y_train_pred = model.predict(X_train_scaled)
y_test_pred = model.predict(X_test_scaled)

y_train_pred_proba = model.predict_proba(X_train_scaled)
y_test_pred_proba = model.predict_proba(X_test_scaled)

print(f"\nPredictions generated:")
print(f"  Train predictions: {len(y_train_pred)}")
print(f"  Test predictions: {len(y_test_pred)}")
print(f"  Prediction probabilities (confidence scores) available")

# ============================================================
#  STEP 6: Evaluate Model Performance
# ============================================================
print("\n" + "="*60)
print("  STEP 6: Model Evaluation")
print("="*60)

train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

print(f"\n📊 ACCURACY:")
print(f"  Train Accuracy: {train_accuracy:.4f} ({100*train_accuracy:.2f}%)")
print(f"  Test Accuracy:  {test_accuracy:.4f} ({100*test_accuracy:.2f}%)")
print(f"  Difference: {100*(train_accuracy - test_accuracy):.2f}% (overfitting check)")

train_precision = precision_score(y_train, y_train_pred)
test_precision = precision_score(y_test, y_test_pred)
print(f"\n🎯 PRECISION (False Positives - when we predict UP wrongly):")
print(f"  Train Precision: {train_precision:.4f} ({100*train_precision:.2f}%)")
print(f"  Test Precision:  {test_precision:.4f} ({100*test_precision:.2f}%)")

train_recall = recall_score(y_train, y_train_pred)
test_recall = recall_score(y_test, y_test_pred)
print(f"\n📈 RECALL (True Positives - when actual UP days predicted as UP):")
print(f"  Train Recall: {train_recall:.4f} ({100*train_recall:.2f}%)")
print(f"  Test Recall:  {test_recall:.4f} ({100*test_recall:.2f}%)")

train_f1 = f1_score(y_train, y_train_pred)
test_f1 = f1_score(y_test, y_test_pred)
print(f"\n⚖️  F1-SCORE (Harmonic mean of precision and recall):")
print(f"  Train F1: {train_f1:.4f}")
print(f"  Test F1:  {test_f1:.4f}")

# Confusion matrix
print(f"\n🔄 CONFUSION MATRIX (Test Set):")
cm = confusion_matrix(y_test, y_test_pred)
print(f"                  Predicted")
print(f"                  DOWN  UP")
print(f"Actual DOWN      {cm[0,0]:4d} {cm[0,1]:4d}")
print(f"       UP        {cm[1,0]:4d} {cm[1,1]:4d}")
print()
print(f"  True Negatives (TN):  {cm[0,0]:4d} (Correct DOWN predictions)")
print(f"  False Positives (FP): {cm[0,1]:4d} (Predicted UP, actually DOWN)")
print(f"  False Negatives (FN): {cm[1,0]:4d} (Predicted DOWN, actually UP)")
print(f"  True Positives (TP):  {cm[1,1]:4d} (Correct UP predictions)")

print(f"\nClassification Report (Test Set):")
print(classification_report(y_test, y_test_pred, target_names=['DOWN (0)', 'UP (1)']))

# ============================================================
#  STEP 7: Feature Importance Analysis
# ============================================================
print("\n" + "="*60)
print("  STEP 7: Feature Importance Analysis")
print("="*60)

feature_importance = model.feature_importances_
feature_importance_df = pd.DataFrame({
    'Feature': FEATURE_COLUMNS,
    'Importance': feature_importance,
    'Importance %': 100 * feature_importance / feature_importance.sum()
}).sort_values('Importance', ascending=False)

print(f"\nFeature Importance (how much each feature contributes to predictions):")
print()
for idx, row in feature_importance_df.iterrows():
    bar = '█' * int(row['Importance %'] / 2)
    print(f"  {row['Feature']:15s} {row['Importance %']:5.1f}% {bar}")

print(f"\nTop 3 features:")
for i, row in feature_importance_df.head(3).iterrows():
    print(f"  {i+1}. {row['Feature']}: {row['Importance %']:.1f}%")

# ============================================================
#  STEP 8: Visualize Results
# ============================================================
print("\n" + "="*60)
print("  STEP 8: Create Visualizations")
print("="*60)

try:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Panel 1: Confusion Matrix Heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['DOWN', 'UP'], 
                yticklabels=['DOWN', 'UP'],
                cbar_kws={'label': 'Count'},
                ax=axes[0])
    axes[0].set_title('Confusion Matrix (Test Set)\nRandom Forest Classifier', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Actual Label')
    axes[0].set_xlabel('Predicted Label')
    
    # Panel 2: Feature Importance Bar Chart
    axes[1].barh(feature_importance_df['Feature'], feature_importance_df['Importance %'], color='steelblue')
    axes[1].set_xlabel('Importance (%)', fontsize=11)
    axes[1].set_title('Feature Importance\nRandom Forest Classifier', fontsize=12, fontweight='bold')
    axes[1].invert_yaxis()
    for i, v in enumerate(feature_importance_df['Importance %']):
        axes[1].text(v + 0.5, i, f'{v:.1f}%', va='center', fontsize=10)
    
    plt.tight_layout()
    
    # Save chart
    chart_path = os.path.join(DATA_PROCESSED_DIR, f'{TICKER}_model_evaluation.png')
    plt.savefig(chart_path, dpi=100, bbox_inches='tight')
    print(f"\n✓ Chart saved: {chart_path}")
    
    plt.show()
except Exception as e:
    print(f"\n⚠️  Could not generate visualization: {e}")

# ============================================================
#  STEP 9: Save Model & Scaler
# ============================================================
print("\n" + "="*60)
print("  STEP 9: Save Model & Scaler")
print("="*60)

# Create models directory if needed
os.makedirs(MODELS_DIR, exist_ok=True)

# Save model
model_path = os.path.join(MODELS_DIR, f'{TICKER}_model.pkl')
joblib.dump(model, model_path)
print(f"\n✓ Model saved: {model_path}")

# Save scaler
scaler_path = os.path.join(MODELS_DIR, f'{TICKER}_scaler.pkl')
joblib.dump(scaler, scaler_path)
print(f"✓ Scaler saved: {scaler_path}")

# ============================================================
#  FINAL SUMMARY
# ============================================================
print("\n" + "="*60)
print("  ✅ PHASE 6 COMPLETE - Model Training & Evaluation")
print("="*60)

print(f"\n📋 SUMMARY:")
print(f"  Dataset: {len(df)} rows with {len(FEATURE_COLUMNS)} features")
print(f"  Train/Test: {len(X_train)}/{len(X_test)} samples")
print(f"  Model: Random Forest (200 trees, max_depth=10)")
print(f"  Test Accuracy: {test_accuracy:.4f} ({100*test_accuracy:.2f}%)")
print(f"  Test F1-Score: {test_f1:.4f}")
print(f"  Files saved: {TICKER}_model.pkl, {TICKER}_scaler.pkl")

print(f"\n🎯 NEXT STEPS:")
print(f"  1. Review model performance metrics above")
print(f"  2. Analyze feature importance (which features matter most)")
print(f"  3. Use model for predictions on new data")
print(f"  4. Consider hyperparameter tuning or ensemble methods")

print(f"\n✅ All phases complete! Ready for deployment.")
print("="*60 + "\n")
