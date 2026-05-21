# notebooks/03_feature_engineering.py
# ============================================================
# PHASE 5 — Feature Engineering
# ============================================================
# Run from the project root with:
#   python notebooks/03_feature_engineering.py
#
# What this phase does:
#   1. Loads our clean processed data
#   2. Calculates 7 technical indicator features step-by-step
#   3. Explains what each feature means with real examples
#   4. Removes NaN rows caused by rolling windows
#   5. Saves the feature-rich DataFrame
#   6. Generates a 6-panel feature analysis chart

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from src.preprocessor       import load_processed_data, save_processed_data
from src.feature_engineering import (
    add_moving_averages,
    add_daily_return,
    add_volatility,
    add_rsi,
    add_volume_ratio,
    build_features,
    FEATURE_COLUMNS
)
from src.config import TICKER, DATA_PROCESSED_DIR


def banner(title):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


# ─────────────────────────────────────────────────────────────
# STEP 1 — Load the processed data from Phase 4
# ─────────────────────────────────────────────────────────────
banner("STEP 1: Load Processed Data")

df = load_processed_data(ticker=TICKER)
print(f"\nLoaded {len(df)} rows")
print(f"Columns so far: {list(df.columns)}")


# ─────────────────────────────────────────────────────────────
# STEP 2 — Add features one by one with explanations
# ─────────────────────────────────────────────────────────────

# We build features step by step here for learning purposes.
# In production (main.py), we call build_features() which does
# all of these in one shot.


# ── FEATURE 1: Moving Averages ────────────────────────────────
banner("FEATURE 1: Moving Averages (MA_10, MA_50, MA_ratio)")

# What are moving averages?
# A 10-day MA = average closing price over the last 10 trading days.
# A 50-day MA = average closing price over the last 50 trading days.
#
# Why two? Because their RELATIONSHIP tells us about momentum:
#   MA_10 > MA_50  → Short-term trend is UP (bullish crossover)
#   MA_10 < MA_50  → Short-term trend is DOWN (bearish crossover)
#
# The MA_ratio column captures this relationship as a single number:
#   MA_ratio = MA_10 / MA_50
#   ratio > 1.0 → MA_10 is above MA_50 → bullish
#   ratio < 1.0 → MA_10 is below MA_50 → bearish

df = add_moving_averages(df)

print("\nSample rows showing Close price and moving averages:")
print("-" * 65)
sample = df[['Date', 'Close', 'MA_10', 'MA_50', 'MA_ratio']].dropna().head(10)
pd.set_option('display.float_format', '{:.3f}'.format)
print(sample.to_string(index=False))

# Show a golden cross example — when MA_10 crosses above MA_50
# This is considered one of the strongest bullish signals in trading
golden_cross = df[(df['MA_10'] > df['MA_50']) & 
                  (df['MA_10'].shift(1) <= df['MA_50'].shift(1))]
if len(golden_cross) > 0:
    print(f"\nGolden cross (MA10 crossed above MA50) detected on:")
    for _, row in golden_cross.head(3).iterrows():
        print(f"  {str(row['Date'])[:10]}  Close=${row['Close']:.2f}  "
              f"MA_ratio={row['MA_ratio']:.4f}")

# Show a death cross — when MA_10 crosses below MA_50
death_cross = df[(df['MA_10'] < df['MA_50']) & 
                 (df['MA_10'].shift(1) >= df['MA_50'].shift(1))]
if len(death_cross) > 0:
    print(f"\nDeath cross (MA10 crossed below MA50) detected on:")
    for _, row in death_cross.head(3).iterrows():
        print(f"  {str(row['Date'])[:10]}  Close=${row['Close']:.2f}  "
              f"MA_ratio={row['MA_ratio']:.4f}")


# ── FEATURE 2: Daily Return ───────────────────────────────────
banner("FEATURE 2: Daily Return (%)")

# Daily return answers: "How much did the price move today compared to yesterday?"
# Formula: (today's Close - yesterday's Close) / yesterday's Close × 100
#
# Why do we need this when we already have Close prices?
# Because the MODEL sees absolute prices like $150 and $153.
# But $3 is a very different move for a $10 stock vs a $1000 stock.
# Daily return normalises this into a percentage that is comparable
# across all stocks and all time periods.

df = add_daily_return(df)

daily = df['Daily_Return'].dropna()
print(f"\nDaily Return statistics:")
print(f"  Average daily change:  {daily.mean():.3f}%")
print(f"  Std deviation:         {daily.std():.3f}%")
print(f"  Best single day:      +{daily.max():.3f}%")
print(f"  Worst single day:      {daily.min():.3f}%")
print(f"  Days with > +3% gain:  {(daily > 3).sum()}")
print(f"  Days with > -3% loss:  {(daily < -3).sum()}")


# ── FEATURE 3: Volatility ─────────────────────────────────────
banner("FEATURE 3: Rolling Volatility (10-day std of returns)")

# Volatility = standard deviation of daily returns over the last 10 days.
# Standard deviation measures how spread out values are from the average.
#
# Low volatility  → Stock is predictable, stable
# High volatility → Stock is jumpy, hard to predict
#
# Why does this matter for prediction?
# When volatility spikes, it often signals uncertainty — news, earnings, etc.
# The model can learn that high volatility periods are harder to predict.
# It also helps distinguish between a "normal" 1% move and an unusual 1% move.

df = add_volatility(df)

vol = df['Volatility_10'].dropna()
print(f"\nVolatility_10 statistics:")
print(f"  Average volatility:  {vol.mean():.3f}%")
print(f"  Max volatility:      {vol.max():.3f}%  ← probably around COVID crash")
print(f"  Min volatility:      {vol.min():.3f}%")

# Find the highest volatility periods (market stress)
top_vol = df.nlargest(5, 'Volatility_10')[['Date', 'Close', 'Volatility_10']]
print(f"\nTop 5 most volatile periods:")
for _, row in top_vol.iterrows():
    print(f"  {str(row['Date'])[:10]}  Close=${row['Close']:.2f}  "
          f"Vol={row['Volatility_10']:.3f}%")


# ── FEATURE 4: RSI ────────────────────────────────────────────
banner("FEATURE 4: RSI — Relative Strength Index (14-day)")

# RSI is a momentum indicator. It answers:
# "Is this stock being bought too aggressively (overbought)?
#  Or has it been sold too hard (oversold)?"
#
# RSI ranges from 0 to 100:
#   RSI > 70 → Overbought → Might be due for a pullback → bearish signal
#   RSI < 30 → Oversold  → Might be due for a bounce   → bullish signal
#   RSI 30–70 → Neutral zone
#
# It's calculated by comparing average gains to average losses
# over the past 14 days. If avg gains >> avg losses, RSI is high.

df = add_rsi(df)

rsi = df['RSI'].dropna()
print(f"\nRSI statistics:")
print(f"  Average RSI:    {rsi.mean():.1f}")
print(f"  Days above 70 (overbought): {(rsi > 70).sum()}")
print(f"  Days below 30 (oversold):   {(rsi < 30).sum()}")
print(f"  Days in neutral zone:       {((rsi >= 30) & (rsi <= 70)).sum()}")

# Show recent RSI with its signal
print(f"\nMost recent 5 RSI values:")
recent_rsi = df[['Date', 'Close', 'RSI', 'Target']].dropna().tail(5)
for _, row in recent_rsi.iterrows():
    signal = ("OVERBOUGHT" if row['RSI'] > 70
              else "OVERSOLD" if row['RSI'] < 30
              else "neutral")
    actual = "UP" if row['Target'] == 1 else "DOWN"
    print(f"  {str(row['Date'])[:10]}  RSI={row['RSI']:.1f}  "
          f"Signal={signal:<12}  Actual={actual}")


# ── FEATURE 5: Volume Ratio ───────────────────────────────────
banner("FEATURE 5: Volume Ratio (today vs 20-day average)")

# Volume is how many shares were traded today.
# Volume Ratio = today's volume / 20-day average volume
#
# Why ratio instead of raw volume?
# Raw volume varies wildly (10M vs 200M shares).
# Volume Ratio normalises it: 1.0 = average day, 2.0 = twice as busy.
#
# Interpreting volume ratio:
#   High ratio + price UP   → Strong buying conviction → bullish
#   High ratio + price DOWN → Strong selling conviction → bearish
#   Low ratio  + any move   → Weak move, not many traders convinced

df = add_volume_ratio(df)

vr = df['Volume_Ratio'].dropna()
print(f"\nVolume_Ratio statistics:")
print(f"  Average ratio:   {vr.mean():.2f}  (should be close to 1.0)")
print(f"  Max ratio:       {vr.max():.2f}×  ← extreme news event")
print(f"  Min ratio:       {vr.min():.2f}×")
print(f"  Days > 2× avg:   {(vr > 2).sum()}")

# Find high-volume days and whether they were UP or DOWN
high_vol_days = df[df['Volume_Ratio'] > 2.0][['Date', 'Volume_Ratio', 'Daily_Return', 'Target']].dropna()
up_on_high_vol   = (high_vol_days['Target'] == 1).sum()
down_on_high_vol = (high_vol_days['Target'] == 0).sum()
print(f"\nOn high-volume days (ratio > 2×):")
print(f"  Stock went UP:   {up_on_high_vol} times")
print(f"  Stock went DOWN: {down_on_high_vol} times")


# ─────────────────────────────────────────────────────────────
# STEP 3 — Run the full build_features() pipeline
# ─────────────────────────────────────────────────────────────
banner("STEP 3: Run Full Feature Pipeline")

# Load fresh (unmodified) copy and run everything at once
df_clean = load_processed_data(ticker=TICKER)
df_features = build_features(df_clean)

print(f"\nFinal dataset shape: {df_features.shape}")
print(f"  Rows: {df_features.shape[0]}  (lost ~50 rows to rolling window warm-up)")
print(f"  Cols: {df_features.shape[1]}")

print(f"\nAll columns in final dataset:")
for i, col in enumerate(df_features.columns, 1):
    marker = " ← FEATURE" if col in FEATURE_COLUMNS else ""
    marker = " ← TARGET"  if col == 'Target' else marker
    print(f"  {i:>2}. {col:<25}{marker}")


# ─────────────────────────────────────────────────────────────
# STEP 4 — Feature statistics summary
# ─────────────────────────────────────────────────────────────
banner("STEP 4: Feature Statistics Summary")

print(f"\nStatistics for all {len(FEATURE_COLUMNS)} feature columns:")
print("-" * 70)
stats = df_features[FEATURE_COLUMNS].describe().round(4)
print(stats.to_string())

# Check for any remaining NaN — there should be NONE
remaining_nan = df_features[FEATURE_COLUMNS].isnull().sum().sum()
print(f"\nRemaining NaN values in features: {remaining_nan}")
if remaining_nan == 0:
    print("All features are complete — no missing values!")
else:
    print(f"Warning: {remaining_nan} NaN values found. Check rolling window logic.")


# ─────────────────────────────────────────────────────────────
# STEP 5 — Feature correlation analysis
# ─────────────────────────────────────────────────────────────
banner("STEP 5: Feature Correlation with Target")

# Correlation measures how strongly each feature moves with the target.
# Values range from -1 (perfect negative) to +1 (perfect positive).
# A feature with correlation near 0 adds little predictive value.

print(f"\nCorrelation of each feature with Target (UP/DOWN):")
print(f"  (Higher absolute value = stronger signal)\n")

correlations = df_features[FEATURE_COLUMNS + ['Target']].corr()['Target'].drop('Target')
correlations_sorted = correlations.abs().sort_values(ascending=False)

for feat in correlations_sorted.index:
    corr_val = correlations[feat]
    bar_len   = int(abs(corr_val) * 40)
    direction = "+" if corr_val > 0 else "-"
    bar       = direction * bar_len
    print(f"  {feat:<20} {corr_val:+.4f}  |{bar}")

print("\nNote: Even small correlations are useful when combined by the model.")
print("Random Forest combines ALL features — weak features matter less.")


# ─────────────────────────────────────────────────────────────
# STEP 6 — Save the featured dataset
# ─────────────────────────────────────────────────────────────
banner("STEP 6: Save Featured Dataset")

# Overwrite the processed CSV with the feature-enriched version
save_processed_data(df_features, ticker=TICKER)

# Verify save
verify = pd.read_csv(
    os.path.join(DATA_PROCESSED_DIR, f"{TICKER}_processed.csv")
)
print(f"\nSaved file has {len(verify)} rows and {len(verify.columns)} columns")
print(f"Feature columns present: "
      f"{all(c in verify.columns for c in FEATURE_COLUMNS)}")


# ─────────────────────────────────────────────────────────────
# STEP 7 — Generate 6-panel feature chart
# ─────────────────────────────────────────────────────────────
banner("STEP 7: Generating Feature Charts")

fig = plt.figure(figsize=(16, 14))
fig.suptitle(f'{TICKER} — Technical Indicator Features',
             fontsize=14, fontweight='500', y=0.98)

# Use GridSpec for flexible layout (3 rows, 2 columns)
gs = gridspec.GridSpec(4, 2, figure=fig, hspace=0.55, wspace=0.3)

dates = pd.to_datetime(df_features['Date'])


# ── Panel 1 (top, full width): Price + Moving Averages ───────
ax1 = fig.add_subplot(gs[0, :])  # span both columns
ax1.plot(dates, df_features['Close'],
         color='#B4B2A9', linewidth=1, label='Close', alpha=0.8)
ax1.plot(dates, df_features['MA_10'],
         color='#534AB7', linewidth=1.5, label='MA 10')
ax1.plot(dates, df_features['MA_50'],
         color='#EF9F27', linewidth=1.5, label='MA 50',
         linestyle='--')
ax1.set_title('Close price with MA 10 and MA 50',
              fontsize=11, fontweight='500')
ax1.set_ylabel('Price (USD)')
ax1.legend(fontsize=9, loc='upper left')
ax1.grid(True, alpha=0.2)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)


# ── Panel 2: Daily Return ─────────────────────────────────────
ax2 = fig.add_subplot(gs[1, 0])
colors_ret = ['#1D9E75' if v >= 0 else '#D85A30'
              for v in df_features['Daily_Return']]
ax2.bar(dates, df_features['Daily_Return'],
        color=colors_ret, alpha=0.75, width=1)
ax2.axhline(0, color='#888780', linewidth=0.8)
ax2.set_title('Daily Return (%)', fontsize=11, fontweight='500')
ax2.set_ylabel('Return (%)')
ax2.grid(True, axis='y', alpha=0.2)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)


# ── Panel 3: RSI ──────────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 1])
ax3.plot(dates, df_features['RSI'],
         color='#534AB7', linewidth=1.2)
ax3.axhline(70, color='#D85A30', linewidth=1,
            linestyle='--', alpha=0.7, label='Overbought (70)')
ax3.axhline(30, color='#1D9E75', linewidth=1,
            linestyle='--', alpha=0.7, label='Oversold (30)')
ax3.fill_between(dates, df_features['RSI'], 70,
                 where=(df_features['RSI'] > 70),
                 alpha=0.15, color='#D85A30')
ax3.fill_between(dates, df_features['RSI'], 30,
                 where=(df_features['RSI'] < 30),
                 alpha=0.15, color='#1D9E75')
ax3.set_title('RSI (14-day)', fontsize=11, fontweight='500')
ax3.set_ylabel('RSI value')
ax3.set_ylim(0, 100)
ax3.legend(fontsize=8)
ax3.grid(True, alpha=0.2)
ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)


# ── Panel 4: Volatility ───────────────────────────────────────
ax4 = fig.add_subplot(gs[2, 0])
ax4.plot(dates, df_features['Volatility_10'],
         color='#D85A30', linewidth=1.2)
ax4.fill_between(dates, df_features['Volatility_10'],
                 alpha=0.15, color='#D85A30')
ax4.set_title('Rolling Volatility (10-day std)', fontsize=11, fontweight='500')
ax4.set_ylabel('Volatility (%)')
ax4.grid(True, alpha=0.2)
ax4.spines['top'].set_visible(False)
ax4.spines['right'].set_visible(False)


# ── Panel 5: Volume Ratio ─────────────────────────────────────
ax5 = fig.add_subplot(gs[2, 1])
colors_vol = ['#1D9E75' if (r > 1.5 and d >= 0)
              else '#D85A30' if (r > 1.5 and d < 0)
              else '#B4B2A9'
              for r, d in zip(df_features['Volume_Ratio'],
                              df_features['Daily_Return'])]
ax5.bar(dates, df_features['Volume_Ratio'],
        color=colors_vol, alpha=0.75, width=1)
ax5.axhline(1.0, color='#888780', linewidth=0.8, linestyle='--')
ax5.set_title('Volume Ratio (vs 20-day avg)', fontsize=11, fontweight='500')
ax5.set_ylabel('Ratio (1.0 = average)')
ax5.grid(True, axis='y', alpha=0.2)
ax5.spines['top'].set_visible(False)
ax5.spines['right'].set_visible(False)


# ── Panel 6: MA Ratio ─────────────────────────────────────────
ax6 = fig.add_subplot(gs[3, :])
ax6.plot(dates, df_features['MA_ratio'],
         color='#534AB7', linewidth=1.4)
ax6.axhline(1.0, color='#888780', linewidth=1,
            linestyle='--', alpha=0.8)
ax6.fill_between(dates, df_features['MA_ratio'], 1.0,
                 where=(df_features['MA_ratio'] >= 1.0),
                 alpha=0.12, color='#1D9E75',
                 label='Bullish (MA10 > MA50)')
ax6.fill_between(dates, df_features['MA_ratio'], 1.0,
                 where=(df_features['MA_ratio'] < 1.0),
                 alpha=0.12, color='#D85A30',
                 label='Bearish (MA10 < MA50)')
ax6.set_title('MA Ratio (MA_10 / MA_50)',
              fontsize=11, fontweight='500')
ax6.set_ylabel('Ratio')
ax6.legend(fontsize=9, loc='upper left')
ax6.grid(True, alpha=0.2)
ax6.spines['top'].set_visible(False)
ax6.spines['right'].set_visible(False)


chart_path = os.path.join(DATA_PROCESSED_DIR,
                           f"{TICKER}_feature_charts.png")
plt.savefig(chart_path, dpi=150, bbox_inches='tight')
print(f"Feature charts saved to: {chart_path}")
plt.show()


# ─────────────────────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────────────────────
banner("PHASE 5 COMPLETE — Summary")

print(f"""
  Features built:       {len(FEATURE_COLUMNS)}
  {chr(10).join('  • ' + f for f in FEATURE_COLUMNS)}

  Final dataset rows:   {len(df_features)}
  Final dataset cols:   {len(df_features.columns)}
  NaN values:           0

  Saved to: data/processed/{TICKER}_processed.csv

  Ready for Phase 6: Model Training
""")
