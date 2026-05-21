# notebooks/02_preprocess.py
# ============================================================
# PHASE 4 — Data Preprocessing
# ============================================================
# Run from the project root folder with:
#   python notebooks/02_preprocess.py
#
# What this phase does:
#   1. Loads raw data from data/raw/AAPL_raw.csv
#   2. Sorts rows by date (oldest → newest)
#   3. Removes rows with missing values
#   4. Creates the Target column (1 = UP, 0 = DOWN)
#   5. Removes the last row (it has no "tomorrow")
#   6. Saves clean data to data/processed/AAPL_processed.csv
#   7. Visualises the target distribution

import sys
import os

# This adds the project root to Python's search path
# so we can import from our src/ folder
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from src.data_loader   import load_raw_data
from src.preprocessor  import (clean_data,
                                create_target_column,
                                save_processed_data)
from src.config import TICKER, DATA_PROCESSED_DIR


# ── HELPER: print a section banner ───────────────────────────────────────────
def banner(title):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Load the raw data we downloaded in Phase 3
# ─────────────────────────────────────────────────────────────────────────────
banner("STEP 1: Load Raw Data")

# load_raw_data() reads data/raw/AAPL_raw.csv into a DataFrame
df_raw = load_raw_data(ticker=TICKER)

print(f"\nLoaded {len(df_raw)} rows and {len(df_raw.columns)} columns")
print(f"Columns: {list(df_raw.columns)}")
print(f"\nFirst 3 rows:")
print(df_raw.head(3).to_string(index=False))


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Clean the data
# ─────────────────────────────────────────────────────────────────────────────
banner("STEP 2: Clean Data (Sort + Remove NaN)")

df_clean = clean_data(df_raw)

# Show before/after counts
print(f"\nBefore cleaning: {len(df_raw)} rows")
print(f"After cleaning:  {len(df_clean)} rows")
print(f"Rows removed:    {len(df_raw) - len(df_clean)}")

# Confirm data is now sorted correctly
print(f"\nOldest date: {df_clean['Date'].min()}")
print(f"Newest date: {df_clean['Date'].max()}")

# Double-check no missing values remain
total_missing = df_clean.isnull().sum().sum()
print(f"\nMissing values after cleaning: {total_missing}")
if total_missing == 0:
    print("Perfect — no missing values!")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Create the Target column
# ─────────────────────────────────────────────────────────────────────────────
banner("STEP 3: Create Target Column (UP=1 / DOWN=0)")

df_labeled = create_target_column(df_clean)

# Show exactly how the target is created for the first few rows
print("\nFirst 6 rows showing Close price and Target:")
print("-" * 55)

# Build a demonstration table manually so it's crystal clear
demo = df_labeled[['Date', 'Close', 'Target']].head(6).copy()

# Add a "Tomorrow's Close" column to make the logic visible
demo['TomorrowClose'] = df_labeled['Close'].shift(-1).head(6)
demo['Direction']     = demo['Target'].map({1: 'UP  (1)', 0: 'DOWN (0)'})

print(f"{'Date':<14} {'Close':>8}  {'Tomorrow':>10}  {'Target':<12}")
print("-" * 55)

for _, row in demo.iterrows():
    tomorrow = f"${row['TomorrowClose']:.2f}" if pd.notna(row['TomorrowClose']) else "  (none)"
    print(f"{str(row['Date'])[:10]:<14} "
          f"${row['Close']:.2f}  "
          f"{tomorrow:>10}   "
          f"{row['Direction']}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Analyse the target distribution
# ─────────────────────────────────────────────────────────────────────────────
banner("STEP 4: Analyse Target Distribution")

up_count   = int(df_labeled['Target'].sum())
down_count = int((df_labeled['Target'] == 0).sum())
total      = up_count + down_count

up_pct   = up_count   / total * 100
down_pct = down_count / total * 100

print(f"\nTotal labeled rows: {total}")
print(f"UP   (Target=1):    {up_count}  ({up_pct:.1f}%)")
print(f"DOWN (Target=0):    {down_count}  ({down_pct:.1f}%)")

# ── WHY BALANCE MATTERS ──────────────────────────────────────────────────────
# If 80% of days are UP, a model that ALWAYS predicts UP
# would score 80% accuracy without learning anything useful.
# This is called the "naive baseline" or "majority class baseline".
# We want our ML model to beat this baseline significantly.

naive_baseline = max(up_pct, down_pct)
print(f"\nNaive baseline accuracy: {naive_baseline:.1f}%")
print("(A model that always guesses the majority class gets this score)")
print("Our trained model must beat this to be useful.")

# ── Check for severe imbalance ───────────────────────────────────────────────
ratio = up_count / down_count if down_count > 0 else float('inf')
if 0.75 <= ratio <= 1.33:
    print("\nBalance check: Good — dataset is reasonably balanced (< 4:3 ratio)")
elif 0.5 <= ratio <= 2.0:
    print("\nBalance check: Acceptable — slight imbalance, model should handle it")
else:
    print("\nBalance check: Warning — significant imbalance detected.")
    print("Consider using class_weight='balanced' in the model.")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — Inspect a few edge cases
# ─────────────────────────────────────────────────────────────────────────────
banner("STEP 5: Inspect Edge Cases")

# Find the biggest single-day gains and drops
df_labeled['daily_change_pct'] = df_labeled['Close'].pct_change() * 100

# 5 biggest UP days
print("\nTop 5 biggest UP days:")
top_gains = (df_labeled[df_labeled['Target'] == 1]
             .nlargest(5, 'daily_change_pct')
             [['Date', 'Close', 'daily_change_pct']])
for _, r in top_gains.iterrows():
    print(f"  {str(r['Date'])[:10]}  Close=${r['Close']:.2f}  "
          f"Change=+{r['daily_change_pct']:.2f}%")

# 5 biggest DOWN days
print("\nTop 5 biggest DOWN days:")
top_losses = (df_labeled[df_labeled['Target'] == 0]
              .nlargest(5, 'daily_change_pct', )
              .nsmallest(5, 'daily_change_pct')
              [['Date', 'Close', 'daily_change_pct']])
top_losses = df_labeled.nsmallest(5, 'daily_change_pct')[['Date','Close','daily_change_pct']]
for _, r in top_losses.iterrows():
    print(f"  {str(r['Date'])[:10]}  Close=${r['Close']:.2f}  "
          f"Change={r['daily_change_pct']:.2f}%")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — Save the processed data
# ─────────────────────────────────────────────────────────────────────────────
banner("STEP 6: Save Processed Data")

save_processed_data(df_labeled, ticker=TICKER)

# Verify the saved file is readable
saved_path = os.path.join(DATA_PROCESSED_DIR, f"{TICKER}_processed.csv")
df_verify  = pd.read_csv(saved_path)
print(f"\nVerification — rows in saved file: {len(df_verify)}")
print(f"Columns in saved file: {list(df_verify.columns)}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 — Create visualisation charts
# ─────────────────────────────────────────────────────────────────────────────
banner("STEP 7: Generating Preprocessing Charts")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
# 2 rows × 2 columns = 4 charts on one page
fig.suptitle(f'{TICKER} — Preprocessing Analysis', fontsize=14,
             fontweight='500', y=0.98)

# ── Chart 1 (top-left): Target distribution bar chart ────────────────────
ax1 = axes[0, 0]
bars = ax1.bar(['DOWN (0)', 'UP (1)'],
               [down_count, up_count],
               color=['#D85A30', '#1D9E75'],
               width=0.5, edgecolor='none')

# Add count labels on top of each bar
for bar, count, pct in zip(bars, [down_count, up_count], [down_pct, up_pct]):
    ax1.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 8,
             f'{count}\n({pct:.1f}%)',
             ha='center', va='bottom', fontsize=11)

ax1.set_title('Target Distribution (UP vs DOWN days)',
              fontsize=12, fontweight='500')
ax1.set_ylabel('Number of Trading Days')
ax1.set_ylim(0, max(up_count, down_count) * 1.2)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.grid(True, axis='y', alpha=0.3)


# ── Chart 2 (top-right): Rolling win rate (UP% over trailing 60 days) ────
ax2 = axes[0, 1]

# rolling(60).mean() on a 0/1 column gives the fraction of UP days
# in each 60-day window — this shows how market sentiment shifts over time
rolling_win_rate = df_labeled['Target'].rolling(window=60).mean() * 100

ax2.plot(df_labeled['Date'], rolling_win_rate,
         color='#534AB7', linewidth=1.2)
ax2.axhline(y=50, color='#888780', linewidth=1,
            linestyle='--', label='50% reference line')
ax2.fill_between(df_labeled['Date'], rolling_win_rate, 50,
                 where=(rolling_win_rate >= 50),
                 alpha=0.15, color='#1D9E75', label='Bullish periods')
ax2.fill_between(df_labeled['Date'], rolling_win_rate, 50,
                 where=(rolling_win_rate < 50),
                 alpha=0.15, color='#D85A30', label='Bearish periods')
ax2.set_title('Rolling 60-Day UP Rate (%)',
              fontsize=12, fontweight='500')
ax2.set_ylabel('% of UP days in last 60 days')
ax2.set_ylim(20, 80)
ax2.legend(fontsize=9)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.grid(True, alpha=0.3)


# ── Chart 3 (bottom-left): Daily % change distribution (histogram) ───────
ax3 = axes[1, 0]

daily_pct = df_labeled['daily_change_pct'].dropna()

# Separate UP and DOWN day changes
up_changes   = daily_pct[df_labeled['Target'] == 1].dropna()
down_changes = daily_pct[df_labeled['Target'] == 0].dropna()

# Plot overlapping histograms — shows the spread of price changes
ax3.hist(down_changes, bins=50, color='#D85A30', alpha=0.6,
         label='DOWN days', edgecolor='none')
ax3.hist(up_changes, bins=50, color='#1D9E75', alpha=0.6,
         label='UP days', edgecolor='none')
ax3.axvline(x=0, color='#444441', linewidth=1, linestyle='--')
ax3.set_title('Distribution of Daily Price Changes',
              fontsize=12, fontweight='500')
ax3.set_xlabel('Daily Price Change (%)')
ax3.set_ylabel('Frequency (number of days)')
ax3.legend(fontsize=9)
ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)
ax3.grid(True, alpha=0.3)


# ── Chart 4 (bottom-right): Monthly UP rate heatmap-style bar chart ──────
ax4 = axes[1, 1]

# Group by month to see which months tend to be bullish or bearish
df_labeled['Month'] = pd.to_datetime(df_labeled['Date']).dt.month
monthly_up_rate = (df_labeled.groupby('Month')['Target']
                   .mean() * 100)

month_names = ['Jan','Feb','Mar','Apr','May','Jun',
               'Jul','Aug','Sep','Oct','Nov','Dec']
colors = ['#1D9E75' if v >= 50 else '#D85A30'
          for v in monthly_up_rate]

ax4.bar(range(1, 13), monthly_up_rate,
        color=colors, width=0.6, edgecolor='none')
ax4.axhline(y=50, color='#888780', linewidth=1, linestyle='--')
ax4.set_xticks(range(1, 13))
ax4.set_xticklabels(month_names, fontsize=9)
ax4.set_title('Average UP Rate by Month',
              fontsize=12, fontweight='500')
ax4.set_ylabel('% of UP days')
ax4.set_ylim(30, 75)
ax4.spines['top'].set_visible(False)
ax4.spines['right'].set_visible(False)
ax4.grid(True, axis='y', alpha=0.3)

# Add value labels on bars
for month, val in monthly_up_rate.items():
    ax4.text(month, val + 0.5, f'{val:.0f}%',
             ha='center', va='bottom', fontsize=8)


plt.tight_layout(pad=2.5)

chart_path = os.path.join(DATA_PROCESSED_DIR,
                           f"{TICKER}_preprocessing_charts.png")
plt.savefig(chart_path, dpi=150, bbox_inches='tight')
print(f"Charts saved to: {chart_path}")
plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
banner("PHASE 4 COMPLETE — Summary")

print(f"""
  Raw rows downloaded:     {len(df_raw)}
  Rows after cleaning:     {len(df_clean)}
  Rows after labeling:     {len(df_labeled)}
  UP   days (Target=1):    {up_count}  ({up_pct:.1f}%)
  DOWN days (Target=0):    {down_count}  ({down_pct:.1f}%)
  Naive baseline:          {naive_baseline:.1f}%
  Saved to:                data/processed/{TICKER}_processed.csv

  Ready for Phase 5: Feature Engineering
""")
