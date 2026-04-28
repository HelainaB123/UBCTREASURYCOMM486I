"""
Robustness Checks for Yield Curve RF Model
============================================
Four robustness checks applied to the 5Y rolling | symmetric configuration
(the best-performing v2 baseline from the standardization comparison):

    1. Walk-forward CV: refit monthly with expanding window, evaluate true
       1-step-ahead forecasts. Eliminates the single train/test split issue.

    2. Seed sensitivity: refit 50 times with seeds 0..49 to characterize
       randomness in the RF result. Reports distribution of key metrics.

    3. Feature ablation: drop each feature group in turn, measure impact
       on DirAcc / RMSE / strategy P&L. Identifies which features carry signal.

    4. Diebold-Mariano test: compare model MSE vs. random walk and AR(1)
       benchmarks. Tests whether outperformance is statistically significant.

Each check reports BOTH model-quality metrics (DirAcc, RMSE, Corr) AND
strategy metrics (Tier 1, T1+T2, Always trade P&L) so the writeup can
discuss model robustness AND strategy robustness separately.

Inputs required in working directory:
    - surprises2 (1).xlsx
    - ICE BofAML MOVE Index (^MOVE).xlsx
    - FRED_API_KEY in environment

Outputs (files saved to working directory):
    - robust_walkforward.csv
    - robust_seeds.csv
    - robust_ablation.csv
    - robust_dm.csv
    - robust_summary.png            (4-panel visualization of headline results)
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
from scipy import stats


# =============================================================================
# CONFIG (mirror v2 + standardization-comparison)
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


# =============================================================================
# 1. STANDARDIZE SURPRISES — 5Y rolling, symmetric (best config)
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
# 2. PULL FRED + MOVE + BUILD FEATURES (one-time)
# =============================================================================
print("Pulling FRED + building features...")
fred = Fred(api_key=FRED_API_KEY)

FRED_SERIES = ["T10Y2YM", "DGS30", "DGS5", "DGS10", "DGS2",
               "FEDFUNDS", "T5YIFR", "VIXCLS",
               "UNRATE", "M2SL", "WTISPLC"]

monthly = pd.DataFrame(index=pd.date_range(PULL_START, pd.Timestamp.today(), freq="ME"))
for s in FRED_SERIES:
    series = fred.get_series(s, observation_start=PULL_START)
    series.index = pd.to_datetime(series.index)
    monthly[s] = series.resample("ME").last()

move_raw = pd.read_excel(MOVE_FILE, skiprows=2, header=None)
move = pd.DataFrame({
    "date":  pd.to_datetime(move_raw[2]),
    "close": move_raw[7].astype(float),
}).dropna().set_index("date").sort_index()
monthly["MOVE"] = move["close"].resample("ME").last()

spf = build_surprises_5Y_symmetric()
for col in ["CPI_Z", "EMS_Z", "UNEMP_Z",
            "CPI_Surprise", "EMS_Surprise", "UNEMP_Surprise"]:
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

# Yield changes for backtest P&L
yields = pd.DataFrame({
    "2Y":  monthly["DGS2"], "5Y":  monthly["DGS5"],
    "10Y": monthly["DGS10"], "30Y": monthly["DGS30"],
})
yield_chg_bps = (yields.shift(-1) - yields) * 100

data = feat.join(targets).dropna()
X_full = data[feat.columns]
y_full = data[["target_2s10s", "target_5s30s"]]


# =============================================================================
# 3. CORE EVALUATION HELPERS
# =============================================================================
def backtest_metrics(pred_train, pred_test, y_test):
    """Return dict with model-quality + strategy metrics for both slopes."""
    sigma = {col: float(pred_train[col].std()) for col in y_test.columns}
    out = {}
    for target_col, front, back in [("target_2s10s", "2Y", "10Y"),
                                     ("target_5s30s", "5Y", "30Y")]:
        slope = "2s10s" if target_col == "target_2s10s" else "5s30s"
        rmse = float(np.sqrt(mean_squared_error(y_test[target_col],
                                                pred_test[target_col])))
        da = float((np.sign(y_test[target_col]) ==
                    np.sign(pred_test[target_col])).mean())
        corr = float(pred_test[target_col].corr(y_test[target_col]))
        out[f"{slope}_RMSE"]   = rmse
        out[f"{slope}_DirAcc"] = da
        out[f"{slope}_Corr"]   = corr

        front_dv01 = DV01_PER_1M[front]
        back_dv01  = DV01_PER_1M[back]
        back_total = BACK_LEG_NOTIONAL_M * back_dv01
        front_notional_m = back_total / front_dv01

        bt = pd.DataFrame(index=pred_test.index)
        bt["pred"] = pred_test[target_col]
        bt["sig"]  = bt["pred"].abs() / sigma[target_col]
        bt["sign"] = np.sign(bt["pred"])
        bt["tier"] = "No trade"
        for name, mult in sorted(TIER_MULTIPLES.items(), key=lambda kv: -kv[1]):
            mask = (bt["sig"] >= mult) & (bt["tier"] == "No trade")
            bt.loc[mask, "tier"] = name

        front_chg = yield_chg_bps[front].reindex(bt.index)
        back_chg  = yield_chg_bps[back].reindex(bt.index)
        bt["pnl"] = bt["sign"] * (-front_chg * front_notional_m * front_dv01
                                   + back_chg * back_total)

        for tier_label, mask in [
            ("T1",       bt["tier"] == "Tier 1 (high)"),
            ("T1+T2",    bt["tier"].isin(["Tier 1 (high)", "Tier 2 (med)"])),
            ("Always",   bt["pnl"].notna()),
        ]:
            trades = bt[mask].dropna(subset=["pnl"])
            if len(trades) == 0:
                out[f"{slope}_{tier_label}_Total"] = 0.0
                continue
            out[f"{slope}_{tier_label}_Total"] = float(trades["pnl"].sum())
    return out


def fit_baseline_model(seed=42, X=None, y=None,
                       train_start=TRAIN_START, train_end=TRAIN_END,
                       test_start=TEST_START):
    """Fit the standard 5Y rolling | symmetric model on a given X/y. Returns
    (pred_train, pred_test, y_test)."""
    if X is None: X = X_full
    if y is None: y = y_full
    train_mask = (X.index >= train_start) & (X.index <= train_end)
    test_mask  = (X.index >= test_start)
    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    model = MultiOutputRegressor(
        RandomForestRegressor(random_state=seed, n_jobs=-1))
    model.fit(X_train_s, y_train)
    pred_tr = pd.DataFrame(model.predict(X_train_s),
                           index=X_train.index, columns=y.columns)
    pred_te = pd.DataFrame(model.predict(X_test_s),
                           index=X_test.index,  columns=y.columns)
    return pred_tr, pred_te, y_test


# =============================================================================
# 4. CHECK 1 — WALK-FORWARD CROSS-VALIDATION
# =============================================================================
# At each test month t, refit the model using all data through t-1, then
# forecast the change from t to t+1. Compare to actual.
print("\n[1/4] Walk-forward CV (this takes a few minutes)...")

wf_predictions = pd.DataFrame(index=y_full.index, columns=y_full.columns,
                               dtype=float)

# Test months: same range as the static split, so results are comparable
test_months = X_full.index[(X_full.index >= TEST_START)]

for i, t in enumerate(test_months):
    # Training data: from TRAIN_START up to t-1 (exclusive of t)
    train_mask = (X_full.index >= TRAIN_START) & (X_full.index < t)
    if train_mask.sum() < 30:  # not enough data
        continue
    X_tr = X_full[train_mask]
    y_tr = y_full[train_mask]

    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_t_s = sc.transform(X_full.loc[[t]])

    m = MultiOutputRegressor(RandomForestRegressor(random_state=42, n_jobs=-1))
    m.fit(X_tr_s, y_tr)
    wf_predictions.loc[t, :] = m.predict(X_t_s).flatten()

    if (i + 1) % 20 == 0:
        print(f"  {i+1}/{len(test_months)} months done")

# For walk-forward, "in-sample sigma" is the train-period sigma at the start
# (we use the static-split train predictions to compute it, for consistency
# with the baseline backtest's tier thresholds)
pred_train_static, _, _ = fit_baseline_model()

# Evaluate
wf_test = wf_predictions.loc[test_months].dropna()
y_test_for_wf = y_full.loc[wf_test.index]
wf_metrics = backtest_metrics(pred_train_static, wf_test, y_test_for_wf)

# Static (single-split) baseline for comparison
_, pred_test_static, y_test_static = fit_baseline_model()
static_metrics = backtest_metrics(pred_train_static, pred_test_static, y_test_static)

wf_df = pd.DataFrame({"static": static_metrics, "walk_forward": wf_metrics})
wf_df.to_csv("robust_walkforward.csv")
print("  saved: robust_walkforward.csv")


# =============================================================================
# 5. CHECK 2 — SEED SENSITIVITY (50 seeds)
# =============================================================================
print("\n[2/4] Seed sensitivity (50 seeds)...")
seeds = list(range(50))
seed_records = []
for s in seeds:
    pred_tr, pred_te, y_te = fit_baseline_model(seed=s)
    rec = backtest_metrics(pred_tr, pred_te, y_te)
    rec["seed"] = s
    seed_records.append(rec)

seed_df = pd.DataFrame(seed_records).set_index("seed")
seed_df.to_csv("robust_seeds.csv")
print(f"  saved: robust_seeds.csv  (50 rows)")


# =============================================================================
# 6. CHECK 3 — FEATURE ABLATION
# =============================================================================
print("\n[3/4] Feature ablation...")

feature_groups = {
    "Rates":          ["FEDFUNDS_level", "FEDFUNDS_chg_1m", "FEDFUNDS_chg_3mavg",
                       "T10Y2Y_level", "T10Y2Y_lag1", "T5YIFR", "slope_5s30s_level"],
    "Volatility":     ["VIX", "MOVE_level", "MOVE_chg_1m"],
    "Surprise z":     ["CPI_z", "EMS_z", "UNEMP_z"],
    "Surprise mom3":  ["CPI_mom3", "EMS_mom3", "UNEMP_mom3"],
    "Macro levels":   ["UNRATE_level", "M2_chg_1m", "WTI_level"],
}

ablation_records = []
# Full model first
pred_tr_full, pred_te_full, y_te_full = fit_baseline_model()
rec = backtest_metrics(pred_tr_full, pred_te_full, y_te_full)
rec["dropped"] = "(none — full model)"
rec["n_features"] = X_full.shape[1]
ablation_records.append(rec)

# Drop each group in turn
for group_name, cols in feature_groups.items():
    keep = [c for c in feat.columns if c not in cols]
    X_drop = data[keep]
    pred_tr, pred_te, y_te = fit_baseline_model(X=X_drop, y=y_full)
    rec = backtest_metrics(pred_tr, pred_te, y_te)
    rec["dropped"] = group_name
    rec["n_features"] = len(keep)
    ablation_records.append(rec)

ablation_df = pd.DataFrame(ablation_records).set_index("dropped")
ablation_df.to_csv("robust_ablation.csv")
print(f"  saved: robust_ablation.csv  ({len(ablation_df)} rows)")


# =============================================================================
# 7. CHECK 4 — DIEBOLD-MARIANO TEST
# =============================================================================
# DM compares two forecast error series. Null: equal predictive accuracy.
# Stat = mean(d) / SE(mean(d)) where d_t = e1_t^2 - e2_t^2.
print("\n[4/4] Diebold-Mariano test vs. naive benchmarks...")


def diebold_mariano(e1, e2, h=1):
    """One-sided DM test: H0 is equal MSE; lower stat => model 1 has lower MSE.
    Returns (stat, p-value-two-sided)."""
    d = (e1 ** 2) - (e2 ** 2)
    d = d.dropna()
    n = len(d)
    if n < 5:
        return np.nan, np.nan
    mean_d = d.mean()
    # Newey-West variance with truncation at h-1 (h=1 forecast → no truncation needed)
    gamma0 = ((d - mean_d) ** 2).mean()
    var = gamma0 / n
    stat = mean_d / np.sqrt(var)
    # Two-sided p-value
    p = 2 * (1 - stats.norm.cdf(abs(stat)))
    return float(stat), float(p)


# Use the static-split predictions for DM (walk-forward also possible)
y_test = y_test_static
pred_test = pred_test_static

dm_records = []
for target_col in ["target_2s10s", "target_5s30s"]:
    actual = y_test[target_col]
    model_err = actual - pred_test[target_col]

    # Benchmarks:
    # (a) Random walk: predict zero change
    rw_pred = pd.Series(0.0, index=actual.index)
    rw_err = actual - rw_pred

    # (b) AR(1): predict t+1 = phi * t. Fit phi on the training-period actuals.
    actual_train = y_full.loc[(y_full.index >= TRAIN_START) &
                              (y_full.index <= TRAIN_END), target_col]
    # AR(1) coefficient: regress y_t on y_{t-1}
    yt   = actual_train.iloc[1:].values
    ytm1 = actual_train.iloc[:-1].values
    phi = float(np.dot(yt, ytm1) / np.dot(ytm1, ytm1))
    # Test set AR(1) predictions: phi * y_{t-1} (need lagged actuals over full
    # period to align with test index)
    actual_full = y_full[target_col]
    ar1_pred = phi * actual_full.shift(1)
    ar1_pred = ar1_pred.reindex(actual.index)
    ar1_err = actual - ar1_pred

    for bench_name, bench_err in [("Random walk", rw_err), ("AR(1)", ar1_err)]:
        stat, p = diebold_mariano(model_err, bench_err)
        dm_records.append({
            "target": target_col,
            "benchmark": bench_name,
            "model_RMSE": float(np.sqrt((model_err ** 2).mean())),
            "bench_RMSE": float(np.sqrt((bench_err.dropna() ** 2).mean())),
            "DM_stat": stat,
            "p_value_2sided": p,
            "interpretation": ("Model better (significant)" if (stat < -1.96)
                               else ("Bench better (significant)" if (stat > 1.96)
                                     else "Not significantly different")),
        })

dm_df = pd.DataFrame(dm_records)
dm_df.to_csv("robust_dm.csv", index=False)
print("  saved: robust_dm.csv")


# =============================================================================
# 8. CONSOLE SUMMARY
# =============================================================================
def fmt_pct(x):  return f"{x:.1%}" if pd.notna(x) else "--"
def fmt_money(x): return f"${x:,.0f}" if pd.notna(x) else "--"
def fmt_num(x, d=4): return f"{x:.{d}f}" if pd.notna(x) else "--"

print("\n" + "=" * 88)
print("ROBUSTNESS CHECK 1 — WALK-FORWARD vs STATIC SPLIT")
print("=" * 88)
print(f"{'Metric':<28} {'Static':>15} {'Walk-forward':>15} {'Δ':>15}")
for k in ["2s10s_DirAcc", "2s10s_Corr", "2s10s_T1_Total", "2s10s_T1+T2_Total",
          "5s30s_DirAcc", "5s30s_Corr", "5s30s_T1_Total", "5s30s_T1+T2_Total"]:
    s = wf_df.loc[k, "static"]
    w = wf_df.loc[k, "walk_forward"]
    diff = w - s
    if "DirAcc" in k:
        print(f"{k:<28} {fmt_pct(s):>15} {fmt_pct(w):>15} "
              f"{fmt_pct(diff) if abs(diff) > 0 else '0%':>15}")
    elif "Total" in k:
        print(f"{k:<28} {fmt_money(s):>15} {fmt_money(w):>15} {fmt_money(diff):>15}")
    else:
        print(f"{k:<28} {fmt_num(s):>15} {fmt_num(w):>15} {fmt_num(diff, 4):>15}")

print("\n" + "=" * 88)
print(f"ROBUSTNESS CHECK 2 — SEED SENSITIVITY ({len(seed_df)} seeds)")
print("=" * 88)
print(f"{'Metric':<28} {'Mean':>12} {'Std':>10} {'Min':>14} {'Max':>14}")
for k in ["2s10s_DirAcc", "2s10s_Corr", "2s10s_T1_Total", "2s10s_T1+T2_Total",
          "5s30s_DirAcc", "5s30s_Corr", "5s30s_T1_Total", "5s30s_T1+T2_Total"]:
    s = seed_df[k]
    if "DirAcc" in k:
        print(f"{k:<28} {fmt_pct(s.mean()):>12} {fmt_pct(s.std()):>10} "
              f"{fmt_pct(s.min()):>14} {fmt_pct(s.max()):>14}")
    elif "Total" in k:
        print(f"{k:<28} {fmt_money(s.mean()):>12} {fmt_money(s.std()):>10} "
              f"{fmt_money(s.min()):>14} {fmt_money(s.max()):>14}")
    else:
        print(f"{k:<28} {fmt_num(s.mean()):>12} {fmt_num(s.std(), 4):>10} "
              f"{fmt_num(s.min()):>14} {fmt_num(s.max()):>14}")

print("\n" + "=" * 88)
print("ROBUSTNESS CHECK 3 — FEATURE ABLATION (impact of dropping each group)")
print("=" * 88)
print(f"{'Dropped group':<22} {'#feat':>5} "
      f"{'2s10s DirAcc':>14} {'2s10s T1+T2 $':>14} "
      f"{'5s30s DirAcc':>14} {'5s30s T1+T2 $':>14}")
for label, row in ablation_df.iterrows():
    print(f"{label:<22} {row['n_features']:>5.0f} "
          f"{fmt_pct(row['2s10s_DirAcc']):>14} "
          f"{fmt_money(row['2s10s_T1+T2_Total']):>14} "
          f"{fmt_pct(row['5s30s_DirAcc']):>14} "
          f"{fmt_money(row['5s30s_T1+T2_Total']):>14}")

print("\n" + "=" * 88)
print("ROBUSTNESS CHECK 4 — DIEBOLD-MARIANO TEST")
print("=" * 88)
print(f"{'Target':<14} {'Benchmark':<14} {'Model RMSE':>12} {'Bench RMSE':>12} "
      f"{'DM stat':>10} {'p (2-sided)':>14} {'Interpretation':>30}")
for _, r in dm_df.iterrows():
    print(f"{r['target']:<14} {r['benchmark']:<14} "
          f"{r['model_RMSE']:>12.4f} {r['bench_RMSE']:>12.4f} "
          f"{r['DM_stat']:>+10.3f} {r['p_value_2sided']:>14.4f} "
          f"{r['interpretation']:>30}")


# =============================================================================
# 9. SUMMARY VISUALIZATION (4-panel)
# =============================================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 9))

# Panel A: Walk-forward vs static — bar chart of headline metrics
ax = axes[0, 0]
metrics_to_plot = ["2s10s_DirAcc", "5s30s_DirAcc"]
x = np.arange(len(metrics_to_plot))
ax.bar(x - 0.2, [wf_df.loc[m, "static"] for m in metrics_to_plot],
       width=0.4, label="Static split", color="#1f77b4")
ax.bar(x + 0.2, [wf_df.loc[m, "walk_forward"] for m in metrics_to_plot],
       width=0.4, label="Walk-forward", color="#ff7f0e")
ax.axhline(0.5, color="black", linestyle="--", linewidth=0.8, alpha=0.6,
           label="Random (50%)")
ax.set_xticks(x)
ax.set_xticklabels([m.replace("_", " ") for m in metrics_to_plot])
ax.set_ylabel("Directional Accuracy")
ax.set_title("Check 1: Walk-forward vs static split")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3, axis="y")

# Panel B: Seed sensitivity — boxplot of DirAcc
ax = axes[0, 1]
seed_data = [seed_df["2s10s_DirAcc"], seed_df["5s30s_DirAcc"]]
ax.boxplot(seed_data, tick_labels=["2s10s", "5s30s"])
ax.axhline(0.5, color="black", linestyle="--", linewidth=0.8, alpha=0.6)
ax.set_ylabel("Directional Accuracy")
ax.set_title(f"Check 2: Seed sensitivity (n={len(seed_df)} seeds)")
ax.grid(True, alpha=0.3, axis="y")

# Panel C: Feature ablation — bar chart of DirAcc impact (vs full model)
ax = axes[1, 0]
ab_for_plot = ablation_df.copy()
full_dir_2s = ab_for_plot.loc["(none — full model)", "2s10s_DirAcc"]
full_dir_5s = ab_for_plot.loc["(none — full model)", "5s30s_DirAcc"]
groups = [g for g in ab_for_plot.index if g != "(none — full model)"]
x = np.arange(len(groups))
delta_2s = [ab_for_plot.loc[g, "2s10s_DirAcc"] - full_dir_2s for g in groups]
delta_5s = [ab_for_plot.loc[g, "5s30s_DirAcc"] - full_dir_5s for g in groups]
ax.bar(x - 0.2, delta_2s, width=0.4, label="2s10s", color="#1f77b4")
ax.bar(x + 0.2, delta_5s, width=0.4, label="5s30s", color="#2ca02c")
ax.axhline(0, color="black", linewidth=0.8)
ax.set_xticks(x)
ax.set_xticklabels(groups, rotation=20, ha="right")
ax.set_ylabel("Δ DirAcc (vs full model)")
ax.set_title("Check 3: Feature ablation impact")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3, axis="y")

# Panel D: DM test — bar chart of DM stats with significance bands
ax = axes[1, 1]
dm_labels = [f"{r['target'].replace('target_', '')}\nvs {r['benchmark']}"
             for _, r in dm_df.iterrows()]
dm_stats = dm_df["DM_stat"].values
colors = ["#2ca02c" if s < -1.96 else ("#d62728" if s > 1.96 else "#7f7f7f")
          for s in dm_stats]
ax.bar(range(len(dm_stats)), dm_stats, color=colors)
ax.axhline(0, color="black", linewidth=0.8)
ax.axhline(-1.96, color="black", linewidth=0.6, linestyle="--",
           label="±1.96 (5% sig)")
ax.axhline(1.96, color="black", linewidth=0.6, linestyle="--")
ax.set_xticks(range(len(dm_labels)))
ax.set_xticklabels(dm_labels, rotation=0, fontsize=8)
ax.set_ylabel("DM statistic")
ax.set_title("Check 4: Diebold-Mariano (negative = model better)")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("robust_summary.png", dpi=130, bbox_inches="tight")
plt.close()

print("\nSaved: robust_summary.png")
