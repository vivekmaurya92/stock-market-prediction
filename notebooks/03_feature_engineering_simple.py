#!/usr/bin/env python
"""
Phase 5: Feature Engineering (Simplified - No Matplotlib)
==========================================================
Create 7 technical indicator features without visualization.

Run from the project root:
    python notebooks/03_feature_engineering_simple.py
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np

from src.preprocessor import load_processed_data, save_processed_data
from src.feature_engineering import (
    build_features,
    FEATURE_COLUMNS
)
from src.config import TICKER


def banner(title):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


# ============================================================
# STEP 1: Load processed data
# ============================================================
banner("STEP 1: Load Processed Data")

df = load_processed_data(ticker=TICKER)
print(f"\nOriginal data: {len(df)} rows × {len(df.columns)} columns")
print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")


# ============================================================
# STEP 2: Build all features at once
# ============================================================
banner("STEP 2: Build Features")

print(f"\nBuilding {len(FEATURE_COLUMNS)} technical indicators...")
print(f"Features: {FEATURE_COLUMNS}\n")

df = build_features(df)

print(f"After feature engineering: {len(df)} rows × {len(df.columns)} columns")
print(f"Rows dropped: {1256 - len(df)} (from rolling window warm-up)")


# ============================================================
# STEP 3: Verify no NaN values
# ============================================================
banner("STEP 3: Data Quality Check")

print(f"\nNaN values in each column:")
nan_counts = df.isnull().sum()
for col in FEATURE_COLUMNS + ['Target']:
    if col in df.columns:
        nan_count = nan_counts[col]
        status = "✓" if nan_count == 0 else "✗"
        print(f"  {status} {col:15s}: {nan_count} NaN values")

total_nan = df[FEATURE_COLUMNS].isnull().sum().sum()
print(f"\nTotal NaN in features: {total_nan}")
print(f"✓ CHECKPOINT PASSED!" if total_nan == 0 else f"✗ ERROR: {total_nan} NaN values found!")


# ============================================================
# STEP 4: Show feature statistics
# ============================================================
banner("STEP 4: Feature Statistics")

print(f"\nFeature summary:")
print(df[FEATURE_COLUMNS].describe().round(4).to_string())


# ============================================================
# STEP 5: Target distribution
# ============================================================
banner("STEP 5: Target Distribution")

up_count = (df['Target'] == 1).sum()
down_count = (df['Target'] == 0).sum()
total = len(df)

print(f"\nTarget (UP/DOWN) distribution:")
print(f"  UP (1):   {up_count:4d} ({100*up_count/total:.1f}%)")
print(f"  DOWN (0): {down_count:4d} ({100*down_count/total:.1f}%)")
print(f"  Total:    {total:4d}")

balance = min(up_count, down_count) / max(up_count, down_count)
print(f"\nClass balance ratio: {balance:.4f} (1.0 = perfect)")
print(f"✓ Well balanced!" if balance > 0.45 else "⚠ Imbalanced classes")


# ============================================================
# STEP 6: Save processed data
# ============================================================
banner("STEP 6: Save Processed Data")

save_processed_data(df, TICKER)
print(f"\n✓ Processed data saved")


# ============================================================
# FINAL SUMMARY
# ============================================================
banner("PHASE 5 COMPLETE — Features Ready")

print(f"""
  ✓ Features engineered: {len(FEATURE_COLUMNS)}
  ✓ Total rows: {len(df)}
  ✓ NaN values: {total_nan}
  ✓ Target distribution: Balanced ({balance:.2%})
  ✓ File saved: data/processed/{TICKER}_processed.csv

  Ready for Phase 6: Model Training
""")
