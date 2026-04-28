"""
Regime-Dependent Random Forest (v3) — comparison vs v2 baseline
================================================================
Builds on v2 by adding regime information from Simon's Bayesian decision tree
(forecasted with logistic regression to avoid look-ahead bias).

Three model variants compared head-to-head:

    BASELINE — v2 model, no regime info (22 features)
    APPROACH A — single RF with regime as a feature (23 features)
    APPROACH B — three sub-models, one per regime (route by regime at inference)

All three:
    - Use 5Y rolling symmetric surprise standardization (best from comparison)
    - Same DV01-neutral backtest with tier thresholds
    - Same train/test split logic
    - Use predicted_regime_lr (forecasted) for both train and test

CRITICAL DATA CAVEAT:
    Regime data starts 2007-12. This cuts training from 156 → 97 months.
    Approach B trains separate models per regime — sample sizes are small
    (~15 rows for regime 0). Treat its sub-results as exploratory.

Inputs required in working directory:
    - surprises2 (1).xlsx
    - ICE BofAML MOVE Index (^MOVE).xlsx
    - logistic_regression_forecast.csv  (regime predictions)
    - FRED_API_KEY in environment

Outputs:
    - regime_comparison_summary.csv: model accuracy + backtest stats
    - Console: side-by-side comparison tables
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
FRED_API_KEY  = os.environ.get("FRED_API_KEY", "YOUR_FRED_API_KEY_HERE")
RAW_SURPRISE_FILE = "surprises2 (1).xlsx"
MOVE_FILE     = "ICE BofAML MOVE Index (^MOVE).xlsx"
REGIME_FILE   = "logistic_regression_forecast.csv"

PULL_START  = "1996-01-01"
TRAIN_END   = "2015-12-31"
TEST_START  = "2016-01-31"
# TRAIN_START will be set dynamically based on regime data availability

DV01_PER_1M = {"2Y": 200, "5Y": 450, "10Y": 650, "30Y": 1800}
BACK_LEG_NOTIONAL_M = 10
TIER_MULTIPLES = {"Tier 1 (high)": 2.0, "Tier 2 (med)": 1.5, "Tier 3 (low)": 1.0}


# =============================================================================
# 1. STANDARDIZE SURPRISES (5Y rolling, symmetric)
# =============================================================================
def build_surprises_5Y_symmetric():
    df = pd.read_excel(RAW_SURPRISE_FILE, sheet_name='Sheet1', index_col='observation_date')
    keep = ['CPI_Surprise', 'EMS_Surprise', 'UNEMP_Surprise']
    df = df[keep + ['INDPROD_Surprise']].copy()
    for col in keep + ['INDPROD_Surprise']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    for col in keep:
        z_col = col.replace('_Surprise', '_Z')
        s = df[col]
        m = s.rolling(window=60, min_periods=1).mean()
        sd = s.rolling(window=60, min_periods=1).std()
        df[z_col] = ((s - m) / sd).fillna(0)

    df.index = pd.to_datetime(df.index) + pd.offsets.MonthEnd(0)
    return df


# =============================================================================
# 2. LOAD FRED + MOVE
# =============================================================================
print("Pulling FRED data...")
fred = Fred(api_key=FRED_API_KEY)

FRED_SERIES = ["T10Y2YM", "DGS30", "DGS5", "DGS10", "DGS2",
               "FEDFUNDS", "T5YIFR", "VIXCLS",
               "UNRATE", "M2SL", "WTISPLC"]

monthly = pd.DataFrame(index=pd.date_range(PULL_START, pd.Timestamp.today(), freq="ME"))
for s in FRED_SERIES:
    series = fred.get_series(s, observation_start=PULL_START)
    series.index = pd.to_datetime(series.index)
    monthly[s] = series.resample("ME").last()

# MOVE
move_raw = pd.read_excel(MOVE_FILE, skiprows=2, header=None)
move = pd.DataFrame({
    "date":  pd.to_datetime(move_raw[2]),
    "close": move_raw[7].astype(float),
}).dropna().set_index("date").sort_index()
monthly["MOVE"] = move["close"].resample("ME").last()

# Surprises
spf = build_surprises_5Y_symmetric()
for col in ["CPI_Z", "EMS_Z", "UNEMP_Z",
            "CPI_Surprise", "EMS_Surprise", "UNEMP_Surprise"]:
    monthly[col] = spf[col]

# Regime — use predicted_regime_lr only (forecastable in real time)
regime = pd.read_csv(REGIME_FILE)
regime.columns = ['date', 'actual_regime', 'predicted_regime_lr']
regime['date'] = pd.to_datetime(regime['date']) + pd.offsets.MonthEnd(0)
regime = regime.set_index('date')
monthly["regime"] = regime["predicted_regime_lr"]

print(f"Regime data spans: {regime.index.min().date()} to {regime.index.max().date()}")


# =============================================================================
# 3. BUILD FEATURES + TARGETS
# =============================================================================
feat = pd.DataFrame(index=monthly.index)
feat["FEDFUNDS_level"]     = monthly["FEDFUNDS"]
feat["FEDFUNDS_chg_1m"]    = monthly["FEDFUNDS"].diff()
feat["FEDFUNDS_chg_3mavg"] = monthly["FEDFUNDS"].diff().rolling(3).mean()
feat["T10Y2Y_level"]       = monthly["T10Y2YM"]
feat["T10Y2Y_lag1"]        = monthly["T10Y2YM"].shift(1)
feat["T5YIFR"]             = monthly["T5YIFR"]
feat["slope_5s30s_level"]  = monthly["DGS30"] - monthly["DGS5"]
feat["VIX"]         = monthly["VIXCLS"]
feat["MOVE_level"]  = monthly["MOVE"]
feat["MOVE_chg_1m"] = monthly["MOVE"].diff()
feat["CPI_z"]       = monthly["CPI_Z"]
feat["EMS_z"]       = monthly["EMS_Z"]
feat["UNEMP_z"]     = monthly["UNEMP_Z"]

def signed_mom3(s):
    return np.sign(s).rolling(3).sum()
feat["CPI_mom3"]   = signed_mom3(monthly["CPI_Surprise"])
feat["EMS_mom3"]   = signed_mom3(monthly["EMS_Surprise"])
feat["UNEMP_mom3"] = signed_mom3(monthly["UNEMP_Surprise"])

feat["UNRATE_level"] = monthly["UNRATE"]
feat["M2_chg_1m"]    = monthly["M2SL"].diff()
feat["WTI_level"]    = monthly["WTISPLC"]

# Targets
slope_2s10s = monthly["T10Y2YM"]
slope_5s30s = monthly["DGS30"] - monthly["DGS5"]
targets = pd.DataFrame({
    "target_2s10s": slope_2s10s.shift(-1) - slope_2s10s,
    "target_5s30s": slope_5s30s.shift(-1) - slope_5s30s,
})

# Yield changes for backtest P&L
yields = pd.DataFrame({
    "2Y":  monthly["DGS2"], "5Y":  monthly["DGS5"],
    "10Y": monthly["DGS10"], "30Y": monthly["DGS30"],
})
yield_chg_bps = (yields.shift(-1) - yields) * 100


# =============================================================================
# 4. CORE PIPELINE — fit a model and run backtest
# =============================================================================
def evaluate_predictions(pred_train, pred_test, y_test, label):
    """Return dict with model accuracy + per-tier backtest stats.
    Also stashes the per-month backtest DataFrame under '_bt_<slope>' keys
    (prefixed with underscore so they're stripped before CSV output) so the
    equity-curve charts can plot the time series of P&L by tier."""
    sigma = {col: float(pred_train[col].std()) for col in y_test.columns}
    results = {"label": label}

    for target_col, front, back in [("target_2s10s", "2Y", "10Y"),
                                     ("target_5s30s", "5Y", "30Y")]:
        slope = "2s10s" if target_col == "target_2s10s" else "5s30s"

        # Model accuracy on the test set
        rmse = float(np.sqrt(mean_squared_error(y_test[target_col], pred_test[target_col])))
        da = float((np.sign(y_test[target_col]) == np.sign(pred_test[target_col])).mean())
        corr = float(pred_test[target_col].corr(y_test[target_col]))
        results[f"{slope}_RMSE"] = rmse
        results[f"{slope}_DirAcc"] = da
        results[f"{slope}_Corr"] = corr

        # Backtest
        front_dv01 = DV01_PER_1M[front]
        back_dv01  = DV01_PER_1M[back]
        back_total_dv01  = BACK_LEG_NOTIONAL_M * back_dv01
        front_notional_m = back_total_dv01 / front_dv01

        bt = pd.DataFrame(index=pred_test.index)
        bt["pred"] = pred_test[target_col]
        bt["pred_abs_sig"] = bt["pred"].abs() / sigma[target_col]
        bt["sign"] = np.sign(bt["pred"])
        bt["tier"] = "No trade"
        for tier_name, mult in sorted(TIER_MULTIPLES.items(), key=lambda kv: -kv[1]):
            mask = (bt["pred_abs_sig"] >= mult) & (bt["tier"] == "No trade")
            bt.loc[mask, "tier"] = tier_name

        front_chg = yield_chg_bps[front].reindex(bt.index)
        back_chg  = yield_chg_bps[back].reindex(bt.index)
        steepener_pnl = (-front_chg * front_notional_m * front_dv01
                          + back_chg * back_total_dv01)
        bt["pnl"] = bt["sign"] * steepener_pnl

        tier_specs = {
            "T1":       bt["tier"] == "Tier 1 (high)",
            "T1+T2":    bt["tier"].isin(["Tier 1 (high)", "Tier 2 (med)"]),
            "T1+T2+T3": bt["tier"] != "No trade",
            "Always":   bt["pnl"].notna(),
        }
        for tier_label, mask in tier_specs.items():
            trades = bt[mask].dropna(subset=["pnl"])
            n = len(trades)
            if n == 0:
                results[f"{slope}_{tier_label}_N"] = 0
                results[f"{slope}_{tier_label}_Hit"] = np.nan
                results[f"{slope}_{tier_label}_Total"] = 0.0
                results[f"{slope}_{tier_label}_DD"] = 0.0
                continue
            pnl = trades["pnl"]
            cum = pnl.cumsum()
            results[f"{slope}_{tier_label}_N"] = n
            results[f"{slope}_{tier_label}_Hit"] = float((pnl > 0).mean())
            results[f"{slope}_{tier_label}_Total"] = float(pnl.sum())
            results[f"{slope}_{tier_label}_DD"] = float((cum - cum.cummax()).min())

        # Stash the full backtest frame for downstream equity-curve plotting.
        # Underscore prefix so this column gets dropped before CSV write.
        results[f"_bt_{slope}"] = bt

    return results


# =============================================================================
# 5. PREP TRAIN / TEST FOR EACH APPROACH
# =============================================================================
data_no_regime = feat.join(targets).dropna()
TRAIN_START_NO_REGIME = data_no_regime.index[
    data_no_regime.index >= "2003-01-31"][0]

# Approach A/B require regime — start later
data_with_regime = feat.assign(regime=monthly["regime"]).join(targets).dropna()
TRAIN_START_WITH_REGIME = data_with_regime.index[
    data_with_regime.index >= "2003-01-31"][0]

print(f"\nTraining sample sizes:")
print(f"  Baseline (no regime):   train start {TRAIN_START_NO_REGIME.date()}, "
      f"{(data_no_regime.index <= TRAIN_END).sum() - (data_no_regime.index < TRAIN_START_NO_REGIME).sum()} months")
print(f"  Regime-dependent:       train start {TRAIN_START_WITH_REGIME.date()}, "
      f"{((data_with_regime.index >= TRAIN_START_WITH_REGIME) & (data_with_regime.index <= TRAIN_END)).sum()} months")


# -----------------------------------------------------------------------------
# BASELINE — v2 model, no regime (uses full training window from 2003)
# -----------------------------------------------------------------------------
print("\nFitting BASELINE (no regime)...")
X = data_no_regime[feat.columns]
y = data_no_regime[["target_2s10s", "target_5s30s"]]
train_mask = (X.index >= TRAIN_START_NO_REGIME) & (X.index <= TRAIN_END)
test_mask  = (X.index >= TEST_START)
X_train, X_test = X[train_mask], X[test_mask]
y_train, y_test = y[train_mask], y[test_mask]

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

model = MultiOutputRegressor(RandomForestRegressor(random_state=42, n_jobs=-1))
model.fit(X_train_s, y_train)
pred_train_base = pd.DataFrame(model.predict(X_train_s), index=X_train.index, columns=y.columns)
pred_test_base  = pd.DataFrame(model.predict(X_test_s),  index=X_test.index,  columns=y.columns)

baseline_results = evaluate_predictions(pred_train_base, pred_test_base,
                                         y_test, "Baseline (no regime)")
baseline_results["n_features"] = X.shape[1]
baseline_results["n_train"] = len(X_train)


# -----------------------------------------------------------------------------
# APPROACH A — single RF, regime added as feature (training starts later)
# -----------------------------------------------------------------------------
print("Fitting APPROACH A (regime as feature)...")
feat_a_cols = list(feat.columns) + ["regime"]
X_a = data_with_regime[feat_a_cols]
y_a = data_with_regime[["target_2s10s", "target_5s30s"]]
train_mask_a = (X_a.index >= TRAIN_START_WITH_REGIME) & (X_a.index <= TRAIN_END)
test_mask_a  = (X_a.index >= TEST_START)
X_train_a, X_test_a = X_a[train_mask_a], X_a[test_mask_a]
y_train_a, y_test_a = y_a[train_mask_a], y_a[test_mask_a]

scaler_a = StandardScaler()
X_train_a_s = scaler_a.fit_transform(X_train_a)
X_test_a_s  = scaler_a.transform(X_test_a)

model_a = MultiOutputRegressor(RandomForestRegressor(random_state=42, n_jobs=-1))
model_a.fit(X_train_a_s, y_train_a)
pred_train_a = pd.DataFrame(model_a.predict(X_train_a_s),
                            index=X_train_a.index, columns=y_a.columns)
pred_test_a  = pd.DataFrame(model_a.predict(X_test_a_s),
                            index=X_test_a.index,  columns=y_a.columns)

approach_a_results = evaluate_predictions(pred_train_a, pred_test_a,
                                           y_test_a, "A: regime as feature")
approach_a_results["n_features"] = X_a.shape[1]
approach_a_results["n_train"] = len(X_train_a)

# Where does regime rank in importance?
print("\n  Approach A — regime feature importance rank:")
for i, target_col in enumerate(y_a.columns):
    imp = pd.Series(model_a.estimators_[i].feature_importances_,
                    index=X_a.columns).sort_values(ascending=False)
    rank = list(imp.index).index("regime") + 1
    print(f"    {target_col}: rank {rank}/{len(imp)} "
          f"(importance={imp['regime']:.3f})")


# -----------------------------------------------------------------------------
# APPROACH B — three sub-models, one per regime
# -----------------------------------------------------------------------------
# APPROACH B has TWO variants:
#   B-raw:      sub-models fit on raw slope changes (suffers from regime-mean
#               drift bias if train- and test-period conditions differ within
#               the same regime label)
#   B-demeaned: sub-models fit on regime-de-meaned targets — predictions
#               capture pure within-regime feature-driven variation
# Fitting both lets us see whether the bias correction matters and whether
# either variant beats the baseline.
# -----------------------------------------------------------------------------
print("\nFitting APPROACH B (sub-models per regime — both variants)...")

train_regimes = X_train_a["regime"].value_counts().sort_index()
print(f"  Training rows per regime: {train_regimes.to_dict()}")
sub_feat_cols = list(feat.columns)


def fit_subModels(demean):
    """Fit one RandomForest per regime. If demean=True, subtract regime mean
    from training targets before fitting. Returns (predictions on train,
    predictions on test, models_dict). Predictions on test are NEVER
    re-centered (no look-ahead bias), so de-meaned predictions stay
    zero-centered. The models_dict is used downstream for feature-importance
    extraction."""
    models, scalers = {}, {}
    means_for_log = {}

    for regime_val in sorted(X_train_a["regime"].unique()):
        mask = X_train_a["regime"] == regime_val
        n = mask.sum()
        if n < 10:
            if not demean:  # only print once
                print(f"  Regime {regime_val}: SKIPPING ({n} rows — too few)")
            continue

        sub_X = X_train_a.loc[mask, sub_feat_cols]
        sub_y_raw = y_train_a.loc[mask]

        if demean:
            sub_y_mean = sub_y_raw.mean()
            sub_y_fit = sub_y_raw - sub_y_mean
            means_for_log[regime_val] = sub_y_mean
        else:
            sub_y_fit = sub_y_raw

        sc = StandardScaler()
        sub_X_s = sc.fit_transform(sub_X)
        m = MultiOutputRegressor(
            RandomForestRegressor(random_state=42, n_jobs=-1))
        m.fit(sub_X_s, sub_y_fit)
        models[regime_val] = m
        scalers[regime_val] = sc

    if demean and means_for_log:
        for regime_val, m in means_for_log.items():
            print(f"  Regime {regime_val}: training mean "
                  f"2s10s={m['target_2s10s']:+.4f}, "
                  f"5s30s={m['target_5s30s']:+.4f}")

    # In-sample preds
    pred_train = pd.DataFrame(index=X_train_a.index, columns=y_a.columns, dtype=float)
    for regime_val, m in models.items():
        mask = X_train_a["regime"] == regime_val
        if mask.sum() == 0:
            continue
        X_sub = scalers[regime_val].transform(
            X_train_a.loc[mask, sub_feat_cols])
        pred_train.loc[mask, :] = m.predict(X_sub)

    # Test preds — route by regime; fall back to most-common regime if unseen
    pred_test = pd.DataFrame(index=X_test_a.index, columns=y_a.columns, dtype=float)
    fallback_regime = train_regimes.idxmax()
    for regime_val in X_test_a["regime"].unique():
        mask = X_test_a["regime"] == regime_val
        use_regime = regime_val if regime_val in models else fallback_regime
        if use_regime not in models:
            pred_test.loc[mask, :] = 0.0
            continue
        X_sub = scalers[use_regime].transform(
            X_test_a.loc[mask, sub_feat_cols])
        pred_test.loc[mask, :] = models[use_regime].predict(X_sub)

    return pred_train.dropna(), pred_test.dropna(), models


print("  Variant 1: raw targets (no de-meaning)")
pred_train_b_raw, pred_test_b_raw, models_b_raw = fit_subModels(demean=False)
approach_b_raw_results = evaluate_predictions(
    pred_train_b_raw, pred_test_b_raw,
    y_test_a.loc[pred_test_b_raw.index],
    "B-raw: sub-models (no de-mean)")
approach_b_raw_results["n_features"] = len(sub_feat_cols)
approach_b_raw_results["n_train"] = len(X_train_a)

print("\n  Variant 2: de-meaned targets")
pred_train_b_dem, pred_test_b_dem, models_b_dem = fit_subModels(demean=True)
approach_b_dem_results = evaluate_predictions(
    pred_train_b_dem, pred_test_b_dem,
    y_test_a.loc[pred_test_b_dem.index],
    "B-demeaned: sub-models")
approach_b_dem_results["n_features"] = len(sub_feat_cols)
approach_b_dem_results["n_train"] = len(X_train_a)


# =============================================================================
# 6. COMPARISON TABLES
# =============================================================================
df = pd.DataFrame([baseline_results,
                   approach_a_results,
                   approach_b_raw_results,
                   approach_b_dem_results]).set_index("label")

# Pull backtest DataFrames aside (used later for equity-curve plotting),
# then drop them so they don't end up in the numeric CSV.
bt_by_model = {}
for label in df.index:
    bt_by_model[label] = {
        "2s10s": df.loc[label, "_bt_2s10s"],
        "5s30s": df.loc[label, "_bt_5s30s"],
    }
df = df.drop(columns=[c for c in df.columns if c.startswith("_bt_")])
df.to_csv("regime_comparison_summary.csv")

def fmt_pct(x):
    return f"{x:.1%}" if pd.notna(x) else "--"
def fmt_money(x):
    return "--" if pd.isna(x) else f"${x:,.0f}"

print("\n" + "=" * 100)
print("MODEL ACCURACY (out-of-sample, 2016-present)")
print("=" * 100)
print(f"{'':<28} {'#feat':>5} {'#train':>7} "
      f"{'2s10s DirAcc':>14} {'2s10s Corr':>11} "
      f"{'5s30s DirAcc':>14} {'5s30s Corr':>11}")
for label, row in df.iterrows():
    print(f"{label:<28} {row['n_features']:>5.0f} {row['n_train']:>7.0f} "
          f"{fmt_pct(row['2s10s_DirAcc']):>14} {row['2s10s_Corr']:>+11.3f} "
          f"{fmt_pct(row['5s30s_DirAcc']):>14} {row['5s30s_Corr']:>+11.3f}")

for slope in ["2s10s", "5s30s"]:
    print("\n" + "=" * 110)
    print(f"{slope.upper()} BACKTEST P&L (DV01-neutral, 10M back-leg)")
    print("=" * 110)
    print(f"{'Configuration':<28} {'Tier':<10} {'N':>4} {'Hit%':>7} "
          f"{'Total $':>15} {'Max DD':>15} {'P&L/|DD|':>10}")
    print("-" * 100)
    for label, row in df.iterrows():
        for tier_label in ["T1", "T1+T2", "T1+T2+T3", "Always"]:
            n     = int(row[f"{slope}_{tier_label}_N"])
            hit   = row[f"{slope}_{tier_label}_Hit"]
            total = row[f"{slope}_{tier_label}_Total"]
            dd    = row[f"{slope}_{tier_label}_DD"]
            # Ratio: positive total / |dd|. Undefined when DD == 0 (no trades
            # or zero-loss streak). Negative total → ratio is reported as
            # negative so a single column captures both magnitude AND sign.
            if dd == 0 or n == 0:
                ratio_str = "--"
            else:
                ratio = total / abs(dd)
                ratio_str = f"{ratio:+.2f}x"
            print(f"{label:<28} {tier_label:<10} {n:>4} {fmt_pct(hit):>7} "
                  f"{fmt_money(total):>15} {fmt_money(dd):>15} {ratio_str:>10}")
        print()

print("\nSaved: regime_comparison_summary.csv")


# =============================================================================
# 7. PREDICTED VS ACTUAL CHARTS WITH REGIME SHADING
# =============================================================================
# Two figures (one per slope), 3 stacked panels (one per model). Background
# is shaded by predicted regime so you can see when each regime applied and
# how each model's predictions look in those periods.
predictions_by_model = {
    "Baseline (no regime)":        pred_test_base,
    "A: regime as feature":        pred_test_a,
    "B-raw: sub-models (no de-mean)": pred_test_b_raw,
    "B-demeaned: sub-models":      pred_test_b_dem,
}
actuals = {
    "target_2s10s": y_test["target_2s10s"],
    "target_5s30s": y_test["target_5s30s"],
}

# Regime colors — pick muted shades so they don't overpower the lines
regime_colors = {0.0: "#fde2e4",  # soft pink
                 1.0: "#e2f0cb",  # soft green
                 2.0: "#cfe1f2"}  # soft blue
regime_labels = {0.0: "Regime 0", 1.0: "Regime 1", 2.0: "Regime 2"}


def shade_regimes(ax, regime_series, x_min, x_max):
    """Shade the axis background by regime over time."""
    # Build contiguous regime spans within the visible x-range
    s = regime_series.dropna().sort_index()
    s = s[(s.index >= x_min) & (s.index <= x_max)]
    if len(s) == 0:
        return

    # Detect contiguous runs of the same regime value
    starts = [s.index[0]]
    values = [s.iloc[0]]
    for i in range(1, len(s)):
        if s.iloc[i] != s.iloc[i - 1]:
            starts.append(s.index[i])
            values.append(s.iloc[i])
    # End point for the last span = last regime observation date (extended
    # slightly to the right to fill the panel)
    ends = starts[1:] + [s.index[-1] + pd.offsets.MonthEnd(1)]

    seen_legend = set()
    for start, end, val in zip(starts, ends, values):
        color = regime_colors.get(val, "white")
        label = regime_labels.get(val) if val not in seen_legend else None
        seen_legend.add(val)
        ax.axvspan(start, end, color=color, alpha=0.45, label=label, zorder=0)


for target_col, slope_label in [("target_2s10s", "2s10s"),
                                 ("target_5s30s", "5s30s")]:
    y_actual = actuals[target_col]
    x_min, x_max = y_actual.index.min(), y_actual.index.max()

    # Four separate charts per slope, each with regime shading. Same model
    # ordering matches the comparison tables: Baseline, A, B-raw, B-demeaned.
    chart_specs = [
        (1, "Baseline (no regime)",           pred_test_base),
        (2, "A: regime as feature",           pred_test_a),
        (3, "B-raw: sub-models (no de-mean)", pred_test_b_raw),
        (4, "B-demeaned: sub-models",         pred_test_b_dem),
    ]

    for chart_n, model_name, pred_df in chart_specs:
        fig, ax = plt.subplots(figsize=(12, 4.5))

        # Shade by regime FIRST so lines overlay it
        shade_regimes(ax, monthly["regime"], x_min, x_max)

        ax.plot(y_actual.index, y_actual.values,
                label="Realized slope change",
                color="#1f77b4", linewidth=1.6, zorder=2)
        if target_col in pred_df.columns:
            ax.plot(pred_df.index, pred_df[target_col].values,
                    label=f"Predicted ({model_name})",
                    color="#ff7f0e", linewidth=1.6, alpha=0.9, zorder=3)
        ax.axhline(0, color="black", linewidth=0.5, alpha=0.5, zorder=1)

        row = df.loc[model_name]
        ax.set_title(
            f"{slope_label} — Chart {chart_n}: {model_name}  "
            f"(DirAcc {fmt_pct(row[f'{slope_label}_DirAcc'])}, "
            f"Corr {row[f'{slope_label}_Corr']:+.3f})",
            fontsize=11)
        ax.set_xlabel("Date")
        ax.set_ylabel("Change (ppt)")
        ax.legend(loc="upper right", fontsize=8, ncol=2)
        ax.grid(True, alpha=0.25, zorder=0)

        plt.tight_layout()
        out_png = f"regime_chart{chart_n}_{slope_label}.png"
        plt.savefig(out_png, dpi=130, bbox_inches="tight")
        plt.close()

    print(f"Saved: regime_chart1..4_{slope_label}.png")


# =============================================================================
# 8. EQUITY CURVE CHARTS — cumulative P&L over time, by model
# =============================================================================
# One chart per model per slope (8 total). Each chart shows 4 cumulative
# P&L lines: T1 only, T1+T2, T1+T2+T3, and Always (every month). Lets you
# see exactly when the strategy made/lost money and how tier filtering
# changes the trajectory.
tier_colors = {
    "T1":       "#1f77b4",  # blue (highest conviction)
    "T1+T2":    "#2ca02c",  # green
    "T1+T2+T3": "#ff7f0e",  # orange
    "Always":   "#7f7f7f",  # gray (baseline reference)
}

model_chart_specs = [
    (1, "Baseline (no regime)"),
    (2, "A: regime as feature"),
    (3, "B-raw: sub-models (no de-mean)"),
    (4, "B-demeaned: sub-models"),
]

for slope_label in ["2s10s", "5s30s"]:
    for chart_n, model_name in model_chart_specs:
        bt = bt_by_model[model_name][slope_label]

        # Build cumulative P&L per tier. For each tier, only the months in
        # that tier's mask contribute P&L; other months have $0 contribution
        # so the cumulative line stays flat between trades.
        tier_masks = {
            "T1":       bt["tier"] == "Tier 1 (high)",
            "T1+T2":    bt["tier"].isin(["Tier 1 (high)", "Tier 2 (med)"]),
            "T1+T2+T3": bt["tier"] != "No trade",
            "Always":   bt["pnl"].notna(),
        }

        fig, ax = plt.subplots(figsize=(12, 5))

        # Regime shading first so lines overlay it
        x_min = bt.index.min()
        x_max = bt.index.max()
        shade_regimes(ax, monthly["regime"], x_min, x_max)

        for tier_label, mask in tier_masks.items():
            # Use 0 for months not in this tier so cumsum is well-defined
            pnl_series = bt["pnl"].where(mask, 0).fillna(0)
            cum = pnl_series.cumsum()
            n = int(mask.sum())

            row = df.loc[model_name]
            total = row[f"{slope_label}_{tier_label}_Total"]
            dd = row[f"{slope_label}_{tier_label}_DD"]
            ratio = (total / abs(dd)) if dd != 0 else None
            ratio_str = f"{ratio:+.2f}x" if ratio is not None else "--"
            label_text = (f"{tier_label} (N={n}, "
                          f"${total/1000:,.0f}K, "
                          f"DD ${dd/1000:,.0f}K, "
                          f"ratio {ratio_str})")

            ax.plot(cum.index, cum.values,
                    label=label_text,
                    color=tier_colors[tier_label],
                    linewidth=1.6 if tier_label != "Always" else 1.2,
                    alpha=0.95 if tier_label != "Always" else 0.7,
                    linestyle="-" if tier_label != "Always" else "--",
                    zorder=3)

        ax.axhline(0, color="black", linewidth=0.5, alpha=0.5, zorder=1)
        ax.set_title(
            f"{slope_label} — Equity Curve {chart_n}: {model_name}",
            fontsize=11)
        ax.set_xlabel("Date")
        ax.set_ylabel("Cumulative P&L ($)")
        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, _: f"${x/1000:,.0f}K"))
        ax.legend(loc="best", fontsize=8, ncol=2)
        ax.grid(True, alpha=0.25, zorder=0)

        plt.tight_layout()
        out_png = f"regime_equity{chart_n}_{slope_label}.png"
        plt.savefig(out_png, dpi=130, bbox_inches="tight")
        plt.close()

    print(f"Saved: regime_equity1..4_{slope_label}.png")


# =============================================================================
# 9. FEATURE IMPORTANCE CHARTS — one per model per slope (8 total)
# =============================================================================
# For Approach A and Baseline: importance comes directly from the single fitted
# RF estimator for the slope. For Approach B (sub-models per regime): each
# regime has its own RF; we average their importances weighted by the number
# of training rows the regime contributed. This represents the model's
# "effective" importance ranking across the routing decisions made at inference.
print("\nGenerating feature importance charts...")


def importance_from_model(multi_output_model, feature_names, target_idx):
    """Pull feature importances from a MultiOutputRegressor for a given target
    column (0 = target_2s10s, 1 = target_5s30s)."""
    return pd.Series(
        multi_output_model.estimators_[target_idx].feature_importances_,
        index=feature_names,
    )


def importance_from_submodels(submodels_dict, feature_names, target_idx,
                               train_X_with_regime):
    """Average importances across regime-specific sub-models, weighted by
    each regime's training-row count."""
    weighted_sum = pd.Series(0.0, index=feature_names)
    total_weight = 0
    for regime_val, m in submodels_dict.items():
        n = (train_X_with_regime["regime"] == regime_val).sum()
        if n == 0:
            continue
        imp = pd.Series(
            m.estimators_[target_idx].feature_importances_,
            index=feature_names,
        )
        weighted_sum += imp * n
        total_weight += n
    return weighted_sum / total_weight if total_weight > 0 else weighted_sum


# Map target column name to integer index in the MultiOutputRegressor
target_idx_map = {"2s10s": 0, "5s30s": 1}

# All four model configurations
fi_specs = [
    (1, "Baseline (no regime)",
        lambda tidx: importance_from_model(model, list(feat.columns), tidx)),
    (2, "A: regime as feature",
        lambda tidx: importance_from_model(
            model_a, list(feat.columns) + ["regime"], tidx)),
    (3, "B-raw: sub-models (no de-mean)",
        lambda tidx: importance_from_submodels(
            models_b_raw, list(feat.columns), tidx, X_train_a)),
    (4, "B-demeaned: sub-models",
        lambda tidx: importance_from_submodels(
            models_b_dem, list(feat.columns), tidx, X_train_a)),
]

for slope_label, target_idx in target_idx_map.items():
    for chart_n, model_name, get_imp in fi_specs:
        imp = get_imp(target_idx).sort_values(ascending=True)

        fig, ax = plt.subplots(figsize=(10, max(6, 0.32 * len(imp))))
        ax.barh(range(len(imp)), imp.values, color="#4a90d9")
        ax.set_yticks(range(len(imp)))
        ax.set_yticklabels(imp.index, fontsize=9)
        ax.set_xlabel("Importance (Gini / impurity reduction)")
        ax.set_title(
            f"{slope_label} — Feature Importance {chart_n}: {model_name}",
            fontsize=11)
        ax.grid(True, alpha=0.3, axis="x")

        plt.tight_layout()
        out_png = f"regime_fi{chart_n}_{slope_label}.png"
        plt.savefig(out_png, dpi=130, bbox_inches="tight")
        plt.close()

    print(f"Saved: regime_fi1..4_{slope_label}.png")
