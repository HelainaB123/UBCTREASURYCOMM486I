"""
Standardization Comparison: 6 configurations
==============================================
Compares the v2 model + tiered backtest across SIX surprise constructions:
    - 3Y rolling × asymmetric (Pos_Z + Neg_Z)
    - 3Y rolling × symmetric (single Z)
    - 5Y rolling × asymmetric
    - 5Y rolling × symmetric
    - Expanding × asymmetric
    - Expanding × symmetric

Asymmetric: separate z-scores for positive vs negative surprises (6 features
            for the 3 macro variables)
Symmetric:  single z-score on the full distribution (3 features)

3-month signed momentum is kept in BOTH versions (fundamentally different
signal — captures persistence, not magnitude).

Inputs required in working directory:
    - surprises2 (1).xlsx          (raw SPF surprises)
    - ICE BofAML MOVE Index (^MOVE).xlsx
    - FRED_API_KEY in environment

Outputs:
    - Console: clean comparison tables
    - standardization_comparison.csv: all numbers for sharing
"""

import os
import certifi
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

import numpy as np
import pandas as pd
from fredapi import Fred
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error


# =============================================================================
# CONFIG
# =============================================================================
FRED_API_KEY = os.environ.get("FRED_API_KEY", "YOUR_FRED_API_KEY_HERE")
RAW_SURPRISE_FILE = "surprises2 (1).xlsx"
MOVE_FILE = "ICE BofAML MOVE Index (^MOVE).xlsx"

PULL_START  = "1996-01-01"
TRAIN_START = "2003-01-31"
TRAIN_END   = "2015-12-31"
TEST_START  = "2016-01-31"

DV01_PER_1M = {"2Y": 200, "5Y": 450, "10Y": 650, "30Y": 1800}
BACK_LEG_NOTIONAL_M = 10
TIER_MULTIPLES = {"Tier 1 (high)": 2.0, "Tier 2 (med)": 1.5, "Tier 3 (low)": 1.0}

WINDOWS = {
    "3Y rolling":   ("rolling", 36),
    "5Y rolling":   ("rolling", 60),
    "Expanding":    ("expanding", None),
}
SYMMETRIES = ["asymmetric", "symmetric"]


# =============================================================================
# 1. STANDARDIZE SURPRISES
# =============================================================================
def standardize_surprises(method, window, symmetry):
    """
    Returns a DataFrame with columns:
      asymmetric: CPI_Pos_Z, CPI_Neg_Z, EMS_Pos_Z, EMS_Neg_Z, UNEMP_Pos_Z, UNEMP_Neg_Z
      symmetric:  CPI_Z, EMS_Z, UNEMP_Z
    Also includes raw *_Surprise cols for momentum.
    """
    df = pd.read_excel(RAW_SURPRISE_FILE, sheet_name='Sheet1', index_col='observation_date')
    surprise_cols = ['CPI_Surprise', 'EMS_Surprise', 'UNEMP_Surprise']
    df = df[surprise_cols + ['INDPROD_Surprise']].copy()
    for col in surprise_cols + ['INDPROD_Surprise']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    def get_mean_std(s):
        if method == "rolling":
            return (s.rolling(window=window, min_periods=1).mean(),
                    s.rolling(window=window, min_periods=1).std())
        elif method == "expanding":
            return (s.expanding(min_periods=1).mean(),
                    s.expanding(min_periods=1).std())

    for col in surprise_cols:
        raw = df[col]

        if symmetry == "asymmetric":
            pos_z_col = col.replace('_Surprise', '_Pos_Z')
            neg_z_col = col.replace('_Surprise', '_Neg_Z')
            df[pos_z_col] = np.nan
            df[neg_z_col] = np.nan

            for sign_label, mask, target_col in [
                ("pos", raw > 0, pos_z_col),
                ("neg", raw < 0, neg_z_col),
            ]:
                vals = raw[mask]
                m, s = get_mean_std(vals)
                z = (vals - m) / s
                df.loc[mask, target_col] = z.values
            df[pos_z_col] = df[pos_z_col].fillna(0)
            df[neg_z_col] = df[neg_z_col].fillna(0)

        else:  # symmetric
            z_col = col.replace('_Surprise', '_Z')
            m, s = get_mean_std(raw)
            df[z_col] = ((raw - m) / s).fillna(0)

    return df


# =============================================================================
# 2. LOAD FRED + MOVE ONCE (shared across all runs)
# =============================================================================
print("Pulling FRED data (one-time)...")
fred = Fred(api_key=FRED_API_KEY)

FRED_SERIES = ["T10Y2YM", "DGS30", "DGS5", "DGS10", "DGS2",
               "FEDFUNDS", "T5YIFR", "VIXCLS",
               "UNRATE", "M2SL", "WTISPLC"]

raw_fred = {}
for s in FRED_SERIES:
    raw_fred[s] = fred.get_series(s, observation_start=PULL_START)

monthly_base = pd.DataFrame(index=pd.date_range(PULL_START, pd.Timestamp.today(), freq="ME"))
for name, s in raw_fred.items():
    s.index = pd.to_datetime(s.index)
    monthly_base[name] = s.resample("ME").last()

# MOVE
move_raw = pd.read_excel(MOVE_FILE, skiprows=2, header=None)
move = pd.DataFrame({
    "date":  pd.to_datetime(move_raw[2]),
    "close": move_raw[7].astype(float),
}).dropna().set_index("date").sort_index()
monthly_base["MOVE"] = move["close"].resample("ME").last()

# Yield changes for P&L
yields = pd.DataFrame({
    "2Y": monthly_base["DGS2"], "5Y": monthly_base["DGS5"],
    "10Y": monthly_base["DGS10"], "30Y": monthly_base["DGS30"],
})
yield_chg_bps = (yields.shift(-1) - yields) * 100


# =============================================================================
# 3. RUN ONE PIPELINE
# =============================================================================
def run_pipeline(spf_df, label, symmetry):
    monthly = monthly_base.copy()

    # Shift surprise dates from month-start to month-end
    spf = spf_df.copy()
    spf.index = pd.to_datetime(spf.index) + pd.offsets.MonthEnd(0)

    # Attach surprise z-scores
    if symmetry == "asymmetric":
        zcols = ["CPI_Pos_Z", "CPI_Neg_Z", "EMS_Pos_Z", "EMS_Neg_Z",
                 "UNEMP_Pos_Z", "UNEMP_Neg_Z"]
    else:
        zcols = ["CPI_Z", "EMS_Z", "UNEMP_Z"]
    for col in zcols:
        monthly[col] = spf[col]
    for col in ["CPI_Surprise", "EMS_Surprise", "UNEMP_Surprise"]:
        monthly[col] = spf[col]

    # Build features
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

    if symmetry == "asymmetric":
        feat["CPI_pos_z"]   = monthly["CPI_Pos_Z"]
        feat["CPI_neg_z"]   = monthly["CPI_Neg_Z"]
        feat["EMS_pos_z"]   = monthly["EMS_Pos_Z"]
        feat["EMS_neg_z"]   = monthly["EMS_Neg_Z"]
        feat["UNEMP_pos_z"] = monthly["UNEMP_Pos_Z"]
        feat["UNEMP_neg_z"] = monthly["UNEMP_Neg_Z"]
    else:
        feat["CPI_z"]   = monthly["CPI_Z"]
        feat["EMS_z"]   = monthly["EMS_Z"]
        feat["UNEMP_z"] = monthly["UNEMP_Z"]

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

    data = feat.join(targets).dropna()
    X = data[feat.columns]
    y = data[["target_2s10s", "target_5s30s"]]

    train_mask = (X.index >= TRAIN_START) & (X.index <= TRAIN_END)
    test_mask  = (X.index >= TEST_START)
    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    model = MultiOutputRegressor(RandomForestRegressor(random_state=42, n_jobs=-1))
    model.fit(X_train_s, y_train)
    pred_train = pd.DataFrame(model.predict(X_train_s), index=X_train.index, columns=y.columns)
    pred_test  = pd.DataFrame(model.predict(X_test_s),  index=X_test.index,  columns=y.columns)

    # Capture per-target feature importance (one underlying RF per target)
    importance = {}
    for i, target_col in enumerate(y.columns):
        est = model.estimators_[i]
        importance[target_col] = pd.Series(est.feature_importances_, index=X.columns)

    sigma = {col: float(pred_train[col].std()) for col in y.columns}
    results = {"label": label, "n_features": len(X.columns),
               "n_train": len(X_train), "n_test": len(X_test),
               "_importance": importance}

    for target_col, front, back in [("target_2s10s", "2Y", "10Y"),
                                     ("target_5s30s", "5Y", "30Y")]:
        slope = "2s10s" if target_col == "target_2s10s" else "5s30s"

        rmse = float(np.sqrt(mean_squared_error(y_test[target_col], pred_test[target_col])))
        da = float((np.sign(y_test[target_col]) == np.sign(pred_test[target_col])).mean())
        corr = float(pred_test[target_col].corr(y_test[target_col]))
        results[f"{slope}_RMSE"] = rmse
        results[f"{slope}_DirAcc"] = da
        results[f"{slope}_Corr"] = corr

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
            "Always":   bt["pnl"].notna(),  # baseline: trade every month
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

    return results


# =============================================================================
# 4. RUN ALL SIX
# =============================================================================
all_results = []
for window_name, (method, window) in WINDOWS.items():
    for symmetry in SYMMETRIES:
        label = f"{window_name} | {symmetry}"
        print(f"  Running: {label}")
        spf = standardize_surprises(method, window, symmetry)
        all_results.append(run_pipeline(spf, label, symmetry))


# =============================================================================
# 5. COMPARISON TABLES
# =============================================================================
df_results = pd.DataFrame(all_results).set_index("label")

# Pull importance dicts aside (they're not for the numeric CSV)
importance_by_label = df_results["_importance"].to_dict()
df_results = df_results.drop(columns=["_importance"])
df_results.to_csv("standardization_comparison.csv")

def fmt_pct(x):
    return f"{x:.1%}" if pd.notna(x) else "--"

def fmt_money(x):
    if pd.isna(x):
        return "--"
    return f"${x:,.0f}"

print("\n" + "=" * 102)
print("MODEL ACCURACY (out-of-sample, 2016-present)")
print("=" * 102)
print(f"{'':<28} {'#feat':>5} {'2s10s RMSE':>11} {'2s10s DirAcc':>14} "
      f"{'2s10s Corr':>11} {'5s30s RMSE':>11} {'5s30s DirAcc':>14} {'5s30s Corr':>11}")
for label, row in df_results.iterrows():
    print(f"{label:<28} {row['n_features']:>5.0f} {row['2s10s_RMSE']:>11.4f} "
          f"{fmt_pct(row['2s10s_DirAcc']):>14} {row['2s10s_Corr']:>+11.3f} "
          f"{row['5s30s_RMSE']:>11.4f} {fmt_pct(row['5s30s_DirAcc']):>14} "
          f"{row['5s30s_Corr']:>+11.3f}")

for slope in ["2s10s", "5s30s"]:
    print("\n" + "=" * 102)
    print(f"{slope.upper()} BACKTEST P&L (DV01-neutral, 10M back-leg)")
    print("=" * 102)
    print(f"{'Configuration':<28} {'Tier':<10} {'N':>4} {'Hit%':>7} "
          f"{'Total $':>15} {'Max DD':>15}")
    print("-" * 90)
    for label, row in df_results.iterrows():
        for tier_label in ["T1", "T1+T2", "T1+T2+T3", "Always"]:
            n     = int(row[f"{slope}_{tier_label}_N"])
            hit   = row[f"{slope}_{tier_label}_Hit"]
            total = row[f"{slope}_{tier_label}_Total"]
            dd    = row[f"{slope}_{tier_label}_DD"]
            print(f"{label:<28} {tier_label:<10} {n:>4} {fmt_pct(hit):>7} "
                  f"{fmt_money(total):>15} {fmt_money(dd):>15}")
        print()

print("Saved full comparison: standardization_comparison.csv")


# =============================================================================
# 6. FEATURE IMPORTANCE BY CONFIGURATION
# =============================================================================
# Build one table per target. Rows = features, columns = configurations.
# Save full tables to CSV; print top-8 features per config to console.
for target_col in ["target_2s10s", "target_5s30s"]:
    slope = "2s10s" if target_col == "target_2s10s" else "5s30s"

    # Union of all feature names across configurations (asymmetric/symmetric
    # versions have different surprise feature names — fill missing with NaN)
    all_features = sorted({
        f for label in importance_by_label
        for f in importance_by_label[label][target_col].index
    })

    imp_table = pd.DataFrame(index=all_features)
    for label in df_results.index:
        imp_table[label] = importance_by_label[label][target_col].reindex(all_features)

    # Sort rows by mean importance across configurations (most important first)
    imp_table = imp_table.assign(_mean=imp_table.mean(axis=1)) \
                         .sort_values("_mean", ascending=False) \
                         .drop(columns="_mean")

    # Save to CSV
    out_csv = f"feature_importance_{slope}.csv"
    imp_table.to_csv(out_csv)

    # Console: top 8 features per configuration
    print("\n" + "=" * 102)
    print(f"TOP 8 FEATURES — {slope.upper()}  (Gini importance from RandomForestRegressor)")
    print("=" * 102)
    for label in df_results.index:
        s = importance_by_label[label][target_col].sort_values(ascending=False).head(8)
        line = ", ".join(f"{name}: {val:.3f}" for name, val in s.items())
        print(f"  {label:<28} {line}")
    print(f"\n  Saved full table: {out_csv}")
