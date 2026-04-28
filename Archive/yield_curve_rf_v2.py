"""
Regime-Dependent Random Forest (v2 - with SPF surprises)
========================================================
Forecasts 1-month-forward change in two U.S. Treasury yield curve slopes:
    - 2s10s (FRED: T10Y2YM)
    - 5s30s (constructed from FRED: DGS30 - DGS5)

CHANGES FROM v1:
    - REPLACED raw macro changes (CPI_chg_1m, PAYEMS_chg_1m) with
      asymmetric z-score surprises (Pos_Z, Neg_Z separately standardized)
    - ADDED unemployment surprises (UNEMP_Pos_Z, UNEMP_Neg_Z)
    - ADDED 3-month signed momentum for CPI, Payrolls, Unemployment
      (sign of surprise: +1 / -1 / 0 summed over last 3 prints)
    - DROPPED INDPRO_chg_1m and INDPROD surprises (rebase artifact in
      input data; treat as known limitation, revisit with ALFRED vintages)
    - KEPT raw levels that aren't surprises: UNRATE_level, M2_chg_1m, WTI_level

Pipeline:
    1. Pull FRED series via fredapi
    2. Load MOVE index from uploaded Excel
    3. Load SPF asymmetric surprises from uploaded CSV
    4. Resample everything to month-end, last observation
    5. Construct features at end-of-month t; target = slope(t+1) - slope(t)
    6. Train/test split: 2003-01 -> 2015-12 train, 2016-01 -> present test
    7. Fit MultiOutputRegressor(RandomForestRegressor) on scaled features
    8. Output predicted vs. actual plot, feature importance plots, metrics

Future injection points (see [INJECT] tags):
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

MOVE_FILE     = "ICE BofAML MOVE Index (^MOVE).xlsx"
SURPRISE_FILE = "surprise_standardized_expanding.csv"


PULL_START  = "1996-01-01"
TRAIN_START = "2003-01-31"
TRAIN_END   = "2015-12-31"
TEST_START  = "2016-01-31"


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
    "UNRATE",     # Unemployment rate level (monthly)
    "M2SL",       # M2 money stock (monthly)
    "WTISPLC",    # WTI crude oil (monthly)
    # Note: CPIAUCSL, PAYEMS, INDPRO removed - replaced by SPF surprises below
]

raw = {}
for s in FRED_SERIES:
    raw[s] = fred.get_series(s, observation_start=PULL_START)

monthly = pd.DataFrame(index=pd.date_range(PULL_START, pd.Timestamp.today(), freq="ME"))
for name, s in raw.items():
    s.index = pd.to_datetime(s.index)
    monthly[name] = s.resample("ME").last()


# =============================================================================
# 2. LOAD MOVE INDEX
# =============================================================================
move_raw = pd.read_excel(MOVE_FILE, skiprows=2, header=None)
move = pd.DataFrame({
    "date":  pd.to_datetime(move_raw[2]),
    "close": move_raw[7].astype(float),
}).dropna().set_index("date").sort_index()

monthly["MOVE"] = move["close"].resample("ME").last()


# =============================================================================
# 3. LOAD SPF SURPRISES
# =============================================================================
# CSV has observation_date at month-start (e.g. 2010-03-01) which represents
# the month of the release. Shift to month-end to align with feature timing.
spf = pd.read_csv(SURPRISE_FILE)
spf["observation_date"] = pd.to_datetime(spf["observation_date"]) + pd.offsets.MonthEnd(0)
spf = spf.set_index("observation_date")

# Attach asymmetric z-scores to the monthly frame
for col in ["CPI_Pos_Z", "CPI_Neg_Z",
            "EMS_Pos_Z", "EMS_Neg_Z",
            "UNEMP_Pos_Z", "UNEMP_Neg_Z"]:
    monthly[col] = spf[col]

# Attach raw surprises (needed to compute signed momentum below)
for col in ["CPI_Surprise", "EMS_Surprise", "UNEMP_Surprise"]:
    monthly[col] = spf[col]


# =============================================================================
# 4. CONSTRUCT FEATURES (all observed at end-of-month t)
# =============================================================================
feat = pd.DataFrame(index=monthly.index)

# --- Yield curve & rates ---
feat["FEDFUNDS_level"]     = monthly["FEDFUNDS"]
feat["FEDFUNDS_chg_1m"]    = monthly["FEDFUNDS"].diff()
feat["FEDFUNDS_chg_3mavg"] = monthly["FEDFUNDS"].diff().rolling(3).mean()
feat["T10Y2Y_level"]       = monthly["T10Y2YM"]
feat["T10Y2Y_lag1"]        = monthly["T10Y2YM"].shift(1)
feat["T5YIFR"]             = monthly["T5YIFR"]
feat["slope_5s30s_level"]  = monthly["DGS30"] - monthly["DGS5"]

# --- Volatility ---
feat["VIX"]         = monthly["VIXCLS"]
feat["MOVE_level"]  = monthly["MOVE"]
feat["MOVE_chg_1m"] = monthly["MOVE"].diff()

# --- Asymmetric surprise z-scores ---
# Each variable gets two features: Pos_Z captures upside-beat magnitude,
# Neg_Z captures downside-miss magnitude. These are standardized separately
# in the input CSV so they're already on comparable scales within each sign.
feat["CPI_pos_z"]   = monthly["CPI_Pos_Z"]
feat["CPI_neg_z"]   = monthly["CPI_Neg_Z"]
feat["EMS_pos_z"]   = monthly["EMS_Pos_Z"]
feat["EMS_neg_z"]   = monthly["EMS_Neg_Z"]
feat["UNEMP_pos_z"] = monthly["UNEMP_Pos_Z"]
feat["UNEMP_neg_z"] = monthly["UNEMP_Neg_Z"]

# --- 3-month signed surprise momentum ---
# Sign of each of the last 3 raw surprises, summed. Range: -3 to +3.
# +3 = three consecutive upside beats; -3 = three consecutive downside misses.
def signed_momentum_3m(s):
    # np.sign returns -1, 0, +1; rolling sum over 3 months
    return np.sign(s).rolling(3).sum()

feat["CPI_mom3"]   = signed_momentum_3m(monthly["CPI_Surprise"])
feat["EMS_mom3"]   = signed_momentum_3m(monthly["EMS_Surprise"])
feat["UNEMP_mom3"] = signed_momentum_3m(monthly["UNEMP_Surprise"])

# --- Non-surprise macro levels ---
feat["UNRATE_level"] = monthly["UNRATE"]
feat["M2_chg_1m"]    = monthly["M2SL"].diff()
feat["WTI_level"]    = monthly["WTISPLC"]

# [INJECT (b)] ---------------------------------------------------------------
# Regime label from Simon's Bayesian decision tree will be appended here as
# a categorical feature. The regime label for month t must come from the
# expanding-window refit (i.e. only uses data through t), not the full-sample
# tree. e.g.:  feat["regime"] = regime_labels_expanding_window
# ---------------------------------------------------------------------------


# =============================================================================
# 5. CONSTRUCT TARGETS
# =============================================================================
slope_2s10s = monthly["T10Y2YM"]
slope_5s30s = monthly["DGS30"] - monthly["DGS5"]

targets = pd.DataFrame({
    "target_2s10s": slope_2s10s.shift(-1) - slope_2s10s,
    "target_5s30s": slope_5s30s.shift(-1) - slope_5s30s,
}, index=monthly.index)


# =============================================================================
# 6. ALIGN, CLEAN, SPLIT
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

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)


# =============================================================================
# 7. FIT MODEL
# =============================================================================
# [INJECT (c)] ---------------------------------------------------------------
# Replace this single train/test split with a walk-forward expanding-window
# loop. See v1 script for detailed comment.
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
# 8. METRICS
# =============================================================================
def directional_accuracy(actual, predicted):
    return float(np.mean(np.sign(actual.values) == np.sign(predicted.values)))

print("=" * 60)
print("OUT-OF-SAMPLE PERFORMANCE (2016 -> present)  [v2 with surprises]")
print("=" * 60)
for col in y.columns:
    rmse = np.sqrt(mean_squared_error(y_test[col], pred_test[col]))
    da   = directional_accuracy(y_test[col], pred_test[col])
    corr = float(pred_test[col].corr(y_test[col]))
    print(f"  {col:15s}  RMSE = {rmse:.4f}   "
          f"Dir.Acc = {da:.1%}   Corr(pred,actual) = {corr:+.3f}")
print()


# =============================================================================
# 9. PLOTS
# =============================================================================
fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
for ax, col, label in zip(axes, y.columns, ["2s10s", "5s30s"]):
    ax.plot(y_test.index, y_test[col], label="Actual", linewidth=1.6)
    ax.plot(pred_test.index, pred_test[col], label="Predicted", linewidth=1.6, alpha=0.85)
    ax.axhline(0, color="black", linewidth=0.6, alpha=0.5)
    ax.axvline(pd.Timestamp(TEST_START), color="gray", linestyle="--",
               linewidth=1, alpha=0.7, label="Train/Test split")
    ax.set_title(f"1M forward change in {label} slope - Out-of-sample (v2)")
    ax.set_ylabel("Change (ppt)")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
axes[-1].set_xlabel("Date")
plt.tight_layout()
plt.savefig("pred_vs_actual_v2.png", dpi=130)
plt.close()

for i, col in enumerate(y.columns):
    est = model.estimators_[i]
    imp = pd.Series(est.feature_importances_, index=X.columns).sort_values()
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(imp.index, imp.values)
    ax.set_title(f"Feature importance - {col} (v2)")
    ax.set_xlabel("Importance (Gini / impurity reduction)")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"feature_importance_{col}_v2.png", dpi=130)
    plt.close()

print("Saved: pred_vs_actual_v2.png, feature_importance_target_2s10s_v2.png, "
      "feature_importance_target_5s30s_v2.png")
