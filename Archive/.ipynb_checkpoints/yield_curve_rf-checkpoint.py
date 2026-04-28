"""
Regime-Dependent Random Forest (v1 - baseline, pre-regime, pre-SPF)
===================================================================
Forecasts 1-month-forward change in two U.S. Treasury yield curve slopes:
    - 2s10s (FRED: T10Y2YM)
    - 5s30s (constructed from FRED: DGS30 - DGS5)

Pipeline:
    1. Pull FRED series via fredapi
    2. Load MOVE index from uploaded Excel
    3. Resample everything to month-end, last observation
    4. Construct features at end-of-month t; target = slope(t+1) - slope(t)
    5. Train/test split: 2002-11 -> 2015-12 train, 2016-01 -> present test
    6. Fit MultiOutputRegressor(RandomForestRegressor) on scaled features
    7. Output predicted vs. actual plot, feature importance plots, metrics

Future injection points (see [INJECT] tags):
    (a) SPF macro surprise features replacing macro level changes
    (b) Regime classifier labels from Simon's Bayesian decision tree
    (c) Walk-forward expanding window CV replacing single train/test split
"""

import os
import certifi
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from fredapi import Fred
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error


# =============================================================================
# CONFIG
# =============================================================================
FRED_API_KEY = os.environ.get("FRED_API_KEY", "YOUR_FRED_API_KEY_HERE")

MOVE_FILE = MOVE_FILE = "ICE BofAML MOVE Index (^MOVE).xlsx"  # uploaded file (same dir)

# Data pull starts well before training start to give rolling calcs room to warm up.
PULL_START = "1996-01-01"

# Training window constrained by MOVE availability (starts 2002-11-12).
# First usable feature row is end of Dec 2002 (need one lag for MOVE change).
TRAIN_START = "2002-11-30"
TRAIN_END   = "2015-12-31"
TEST_START  = "2016-01-31"
# Test end = last available month-end after feature/target construction.


# =============================================================================
# 1. PULL FRED DATA
# =============================================================================
fred = Fred(api_key=FRED_API_KEY)

FRED_SERIES = [
    "T10Y2YM",    # 10Y-2Y slope (monthly, already a spread)
    "DGS30",      # 30Y constant maturity (daily)
    "DGS5",       # 5Y constant maturity (daily)
    "FEDFUNDS",   # Effective fed funds (monthly)
    "T5YIFR",     # 5Y5Y forward inflation (daily)
    "VIXCLS",     # VIX close (daily)
    "CPIAUCSL",   # CPI all items (monthly)
    "PAYEMS",     # Nonfarm payrolls (monthly)
    "UNRATE",     # Unemployment rate (monthly)
    "INDPRO",     # Industrial production (monthly)
    "M2SL",       # M2 money stock (monthly)
    "WTISPLC",    # WTI crude oil (monthly)
]

raw = {}
for s in FRED_SERIES:
    raw[s] = fred.get_series(s, observation_start=PULL_START)

# Resample every series to month-end last observation.
# For series that are already monthly this is a no-op alignment.
monthly = pd.DataFrame(index=pd.date_range(PULL_START, pd.Timestamp.today(), freq="ME"))
for name, s in raw.items():
    s.index = pd.to_datetime(s.index)
    monthly[name] = s.resample("ME").last()


# =============================================================================
# 2. LOAD MOVE INDEX (uploaded Excel)
# =============================================================================
# File structure: 2 header rows, then data. Columns:
#   0,1 = empty     2 = date (datetime)     3 = open    4 = high
#   5 = low         6 = close               7 = adj close    8 = volume
move_raw = pd.read_excel(MOVE_FILE, skiprows=2, header=None)
move = pd.DataFrame({
    "date":  pd.to_datetime(move_raw[2]),
    "close": move_raw[7].astype(float),  # Adj Close column
}).dropna().set_index("date").sort_index()

monthly["MOVE"] = move["close"].resample("ME").last()


# =============================================================================
# 3. CONSTRUCT FEATURES (all observed at end-of-month t)
# =============================================================================
feat = pd.DataFrame(index=monthly.index)

# --- Yield curve & rates ---
feat["FEDFUNDS_level"]    = monthly["FEDFUNDS"]
feat["FEDFUNDS_chg_1m"]   = monthly["FEDFUNDS"].diff()
feat["FEDFUNDS_chg_3mavg"] = monthly["FEDFUNDS"].diff().rolling(3).mean()
feat["T10Y2Y_level"]      = monthly["T10Y2YM"]
feat["T10Y2Y_lag1"]       = monthly["T10Y2YM"].shift(1)
feat["T5YIFR"]            = monthly["T5YIFR"]
feat["slope_5s30s_level"] = monthly["DGS30"] - monthly["DGS5"]

# --- Volatility ---
feat["VIX"]         = monthly["VIXCLS"]
feat["MOVE_level"]  = monthly["MOVE"]
feat["MOVE_chg_1m"] = monthly["MOVE"].diff()

# --- Macro levels (monthly changes) ---
# [INJECT (a)] ---------------------------------------------------------------
# These four macro-change features will be REPLACED by SPF standardized
# surprises (actual - SPF consensus, z-scored within expanding window) once
# the SPF alignment script is wired in. Keep variable names symmetric so the
# downstream code (scaling, model fit, importance plots) needs no changes.
# ---------------------------------------------------------------------------
feat["CPI_chg_1m"]    = monthly["CPIAUCSL"].diff()
feat["PAYEMS_chg_1m"] = monthly["PAYEMS"].diff()
feat["UNRATE_level"]  = monthly["UNRATE"]
feat["INDPRO_chg_1m"] = monthly["INDPRO"].diff()
feat["M2_chg_1m"]     = monthly["M2SL"].diff()
feat["WTI_level"]     = monthly["WTISPLC"]

# [INJECT (b)] ---------------------------------------------------------------
# Regime label from Simon's Bayesian decision tree will be appended here as
# a categorical feature (one-hot or integer encoded). The regime label for
# month t must come from the expanding-window refit (i.e. only uses data
# through t), not the full-sample tree.
# e.g.:  feat["regime"] = regime_labels_expanding_window
# ---------------------------------------------------------------------------


# =============================================================================
# 4. CONSTRUCT TARGETS
# =============================================================================
# Target for month t = slope(t+1) - slope(t).
# slope(t) is observed at end-of-month t; slope(t+1) at end-of-month t+1.
slope_2s10s = monthly["T10Y2YM"]
slope_5s30s = monthly["DGS30"] - monthly["DGS5"]

targets = pd.DataFrame({
    "target_2s10s": slope_2s10s.shift(-1) - slope_2s10s,
    "target_5s30s": slope_5s30s.shift(-1) - slope_5s30s,
}, index=monthly.index)


# =============================================================================
# 5. ALIGN, CLEAN, SPLIT
# =============================================================================
data = feat.join(targets).dropna()

X = data[feat.columns]
y = data[["target_2s10s", "target_5s30s"]]

train_mask = (X.index >= TRAIN_START) & (X.index <= TRAIN_END)
test_mask  = (X.index >= TEST_START)

X_train, X_test = X[train_mask], X[test_mask]
y_train, y_test = y[train_mask], y[test_mask]

print(f"Train: {X_train.index.min().date()} -> {X_train.index.max().date()}  "
      f"({len(X_train)} rows)")
print(f"Test:  {X_test.index.min().date()} -> {X_test.index.max().date()}  "
      f"({len(X_test)} rows)")
print(f"Features ({X.shape[1]}): {list(X.columns)}\n")

# --- Standardize (fit on TRAIN ONLY) ---
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)


# =============================================================================
# 6. FIT MODEL
# =============================================================================
# [INJECT (c)] ---------------------------------------------------------------
# Replace this single train/test split with a walk-forward expanding-window
# loop: for each test month t, refit scaler + model on all data through
# t-1 (so the regime labels from (b) are also computed expanding-window).
# Collect one-step-ahead predictions into a single series for evaluation.
# ---------------------------------------------------------------------------
model = MultiOutputRegressor(
    RandomForestRegressor(random_state=42, n_jobs=-1)
)
model.fit(X_train_s, y_train)

pred_test = pd.DataFrame(
    model.predict(X_test_s),
    index=X_test.index,
    columns=y.columns,
)


# =============================================================================
# 7. METRICS
# =============================================================================
def directional_accuracy(actual, predicted):
    # Treat zero as a miss on both sides.
    return float(np.mean(np.sign(actual.values) == np.sign(predicted.values)))

print("=" * 60)
print("OUT-OF-SAMPLE PERFORMANCE (2016 -> present)")
print("=" * 60)
for col in y.columns:
    rmse = np.sqrt(mean_squared_error(y_test[col], pred_test[col]))
    da   = directional_accuracy(y_test[col], pred_test[col])
    print(f"  {col:15s}  RMSE = {rmse:.4f} bps   Dir.Acc = {da:.1%}")
print()


# =============================================================================
# 8. PLOTS
# =============================================================================
# --- Predicted vs actual, two panels stacked ---
fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
for ax, col, label in zip(axes, y.columns, ["2s10s", "5s30s"]):
    ax.plot(y_test.index, y_test[col], label="Actual", linewidth=1.6)
    ax.plot(pred_test.index, pred_test[col], label="Predicted", linewidth=1.6, alpha=0.85)
    ax.axhline(0, color="black", linewidth=0.6, alpha=0.5)
    ax.axvline(pd.Timestamp(TEST_START), color="gray", linestyle="--",
               linewidth=1, alpha=0.7, label="Train/Test split")
    ax.set_title(f"1M forward change in {label} slope - Out-of-sample")
    ax.set_ylabel("Change (ppt)")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
axes[-1].set_xlabel("Date")
plt.tight_layout()
plt.savefig("pred_vs_actual.png", dpi=130)
plt.close()

# --- Feature importance, one chart per target ---
for i, col in enumerate(y.columns):
    est = model.estimators_[i]
    imp = pd.Series(est.feature_importances_, index=X.columns).sort_values()
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(imp.index, imp.values)
    ax.set_title(f"Feature importance - {col}")
    ax.set_xlabel("Importance (Gini / impurity reduction)")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"feature_importance_{col}.png", dpi=130)
    plt.close()

print("Saved: pred_vs_actual.png, feature_importance_target_2s10s.png, "
      "feature_importance_target_5s30s.png")
