#!/usr/bin/env python
"""
Generate training charts PNG without matplotlib recursion issues
Uses text-based output and simplified plotting
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from src.preprocessor import load_processed_data
from src.feature_engineering import FEATURE_COLUMNS
from src.config import TICKER, TEST_SIZE, RANDOM_STATE, MODELS_DIR
from src.model import prepare_data
import joblib

# ============================================================
# Load data and model
# ============================================================
print("Loading data and model...")
df = load_processed_data(ticker=TICKER)
X_train, X_test, y_train, y_test, scaler = prepare_data(df)

model = joblib.load(os.path.join(MODELS_DIR, f'{TICKER}_model.pkl'))

# ============================================================
# Generate predictions and calculate metrics
# ============================================================
y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)
y_pred_proba_test = model.predict_proba(X_test)[:, 1]

train_acc = model.score(X_train, y_train)
test_acc = model.score(X_test, y_test)

# Cross-validation (approximate from training data)
from sklearn.model_selection import cross_val_score
cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')

# Feature importances
importances = model.feature_importances_
indices = np.argsort(importances)[::-1]

# ============================================================
# Create image-based chart
# ============================================================
print("Creating training charts image...")

# Image dimensions
width, height = 1400, 900
img = Image.new('RGB', (width, height), color='white')
draw = ImageDraw.Draw(img)

# Try to use a system font
try:
    title_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
    header_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
    text_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 12)
    small_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 10)
except:
    # Fallback to default font
    title_font = ImageFont.load_default()
    header_font = ImageFont.load_default()
    text_font = ImageFont.load_default()
    small_font = ImageFont.load_default()

# Colors
color_bg = (255, 255, 255)
color_text = (40, 40, 40)
color_blue = (83, 74, 183)
color_green = (29, 158, 117)
color_red = (216, 90, 48)
color_border = (200, 200, 200)

# Title
draw.text((width//2 - 200, 20), f'{TICKER} — Model Training Analysis', 
          font=title_font, fill=color_text)

# ============================================================
# Section 1: Feature Importances (Top Left)
# ============================================================
section_x, section_y = 30, 70
section_w, section_h = 320, 350

draw.rectangle([section_x, section_y, section_x + section_w, section_y + section_h], 
               outline=color_border, width=1)
draw.text((section_x + 10, section_y + 10), 'Feature Importances', 
          font=header_font, fill=color_blue)

y_pos = section_y + 50
for rank, i in enumerate(indices, 1):
    feat_name = FEATURE_COLUMNS[i][:12]  # Truncate long names
    importance_pct = importances[i] * 100
    bar_width = int(importance_pct * 2)
    
    # Draw bar
    draw.rectangle([section_x + 150, y_pos, section_x + 150 + bar_width, y_pos + 12],
                   fill=color_blue)
    # Draw text
    draw.text((section_x + 10, y_pos - 2), f'{rank}. {feat_name}', 
              font=small_font, fill=color_text)
    draw.text((section_x + 250, y_pos - 2), f'{importance_pct:.1f}%', 
              font=small_font, fill=color_text)
    y_pos += 25

# ============================================================
# Section 2: Cross-Validation Scores (Top Right)
# ============================================================
section_x2 = 400
section_y2 = 70
section_w2 = 320
section_h2 = 350

draw.rectangle([section_x2, section_y2, section_x2 + section_w2, section_y2 + section_h2], 
               outline=color_border, width=1)
draw.text((section_x2 + 10, section_y2 + 10), '5-Fold Cross-Validation', 
          font=header_font, fill=color_green)

y_pos = section_y2 + 50
for fold, score in enumerate(cv_scores, 1):
    bar_width = int(score * 250)
    bar_color = color_green if score > 0.5 else color_red
    
    # Draw bar
    draw.rectangle([section_x2 + 60, y_pos, section_x2 + 60 + bar_width, y_pos + 15],
                   fill=bar_color)
    # Draw text
    draw.text((section_x2 + 10, y_pos), f'Fold {fold}', font=small_font, fill=color_text)
    draw.text((section_x2 + 220, y_pos), f'{score*100:.1f}%', font=small_font, fill=color_text)
    y_pos += 30

# Mean CV score
draw.text((section_x2 + 10, y_pos + 20), 
          f"Mean: {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%",
          font=small_font, fill=color_green)

# ============================================================
# Section 3: Model Performance (Bottom Left)
# ============================================================
section_x3 = 30
section_y3 = 450
section_w3 = 320
section_h3 = 350

draw.rectangle([section_x3, section_y3, section_x3 + section_w3, section_y3 + section_h3], 
               outline=color_border, width=1)
draw.text((section_x3 + 10, section_y3 + 10), 'Train vs Test Accuracy', 
          font=header_font, fill=color_blue)

# Draw bars
y_pos = section_y3 + 80
categories = ['Baseline', 'Train', 'Test']
values = [0.5289, train_acc, test_acc]
colors = [color_border, color_blue, color_green]
bar_height = 30

for cat, val, col in zip(categories, values, colors):
    bar_width = int(val * 250)
    draw.rectangle([section_x3 + 100, y_pos, section_x3 + 100 + bar_width, y_pos + bar_height],
                   fill=col)
    draw.text((section_x3 + 10, y_pos + 5), cat, font=small_font, fill=color_text)
    draw.text((section_x3 + 220, y_pos + 5), f'{val*100:.1f}%', font=small_font, fill=color_text)
    y_pos += 50

# Gap indicator
gap = train_acc - test_acc
draw.text((section_x3 + 10, section_y3 + 280), 
          f"Overfitting Gap: {gap*100:.1f}%",
          font=small_font, fill=color_red if gap > 0.15 else color_green)

# ============================================================
# Section 4: Model Metadata (Bottom Right)
# ============================================================
section_x4 = 400
section_y4 = 450
section_w4 = 320
section_h4 = 350

draw.rectangle([section_x4, section_y4, section_x4 + section_w4, section_y4 + section_h4], 
               outline=color_border, width=1)
draw.text((section_x4 + 10, section_y4 + 10), 'Model Configuration', 
          font=header_font, fill=color_blue)

info_lines = [
    f"Algorithm: RandomForestClassifier",
    f"Trees: {model.n_estimators}",
    f"Max Depth: {model.max_depth}",
    f"Features: {model.n_features_in_}",
    f"Training Samples: {len(X_train)}",
    f"Test Samples: {len(X_test)}",
    f"",
    f"Training Accuracy: {train_acc*100:.2f}%",
    f"Test Accuracy: {test_acc*100:.2f}%",
    f"CV Mean: {cv_scores.mean()*100:.2f}%",
]

y_pos = section_y4 + 50
for line in info_lines:
    draw.text((section_x4 + 10, y_pos), line, font=small_font, fill=color_text)
    y_pos += 25

# ============================================================
# Additional section: Top 3 features (Right side)
# ============================================================
section_x5 = 770
section_y5 = 70

draw.text((section_x5 + 10, section_y5), 'Top 3 Features', font=header_font, fill=color_blue)

y_pos = section_y5 + 50
for rank, i in enumerate(indices[:3], 1):
    feat_name = FEATURE_COLUMNS[i]
    importance_pct = importances[i] * 100
    draw.text((section_x5 + 10, y_pos), 
              f"{rank}. {feat_name}: {importance_pct:.1f}%",
              font=small_font, fill=color_text)
    y_pos += 30

# ============================================================
# Save the image
# ============================================================
chart_path = os.path.join(MODELS_DIR, f"{TICKER}_training_charts.png")
img.save(chart_path)
print(f"✓ Charts saved: {chart_path}")

# ============================================================
# Print summary
# ============================================================
print(f"""
╔══════════════════════════════════════════════╗
║         TRAINING CHARTS GENERATED            ║
╚══════════════════════════════════════════════╝

File: {chart_path}
Size: 1400x900 pixels

Contents:
  ✓ Feature Importances (top left)
  ✓ 5-Fold Cross-Validation (top right)
  ✓ Train vs Test Accuracy (bottom left)
  ✓ Model Configuration (bottom right)
  ✓ Top 3 Features (right side)

Model Summary:
  • Algorithm: RandomForestClassifier
  • Trees: {model.n_estimators}
  • Max Depth: {model.max_depth}
  • Training Accuracy: {train_acc*100:.2f}%
  • Test Accuracy: {test_acc*100:.2f}%
  • CV Mean: {cv_scores.mean()*100:.2f}%
""")
