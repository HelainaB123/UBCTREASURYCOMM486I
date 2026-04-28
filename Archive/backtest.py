"""
Backtest for yield curve RF v2 model — DV01-neutral curve trades
=================================================================
Strategy:
    - Signal at end of month t: predicted 1M-forward change in slope
    - Three conviction tiers based on |predicted change| vs std(in-sample preds)
        Tier 1 (highest): |pred| > 2.0 * sigma_insample
        Tier 2 (medium):  |pred| > 1.5 * sigma_insample
        Tier 3 (lowest):  |pred| > 1.0 * sigma_insample
    - Threshold is FIXED using in-sample (training) predictions only (no look-ahead)
    - Trade direction: +1 if predicted steepening, -1 if predicted flattening
    - Hold for one month, close at end of month t+1

Trade sizing (DV01-neutral, back-leg anchored at $10M notional):
    - 2s10s steepener: LONG 32.5M 2Y, SHORT 10M 10Y
    - 5s30s steepener: LONG 40M 5Y, SHORT 10M 30Y
    - Flattener: reverse each

Look-ahead bias control:
    - Model fit on train set ONLY (2003-2015)
    - Threshold sigma = std of training-period predictions (fixed before test)
    - No test-period information used to define strategy

Outputs:
    - backtest_equity_curves.png
    - backtest_trades_2s10s.csv, backtest_trades_5s30s.csv
    - Console metrics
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

# DV01 per $1M notional (static approximation)
DV01_PER_1M = {"2Y": 200, "5Y": 450, "10Y": 650, "30Y": 1800}
BACK_LEG_NOTIONAL_M = 10
TIER_MULTIPLES = {"Tier 1 (high)": 2.0, "Tier 2 (med)": 1.5, "Tier 3 (low)": 1.0}


# =============================================================================
# 1. REBUILD v2 MODEL INLINE
# =============================================================================
fred = Fred(api_key=FRED_API_KEY)

FRED_SERIES = ["T10Y2YM", "DGS30", "DGS5", "DGS10", "DGS2",
               "FEDFUNDS", "T5YIFR", "VIXCLS",
               "UNRATE", "M2SL", "WTISPLC"]

raw = {}
for s in FRED_SERIES:
    raw[s] = fred.get_series(s, observation_start=PULL_START)

monthly = pd.DataFrame(index=pd.date_range(PULL_START, pd.Timestamp.today(), freq="ME"))
for name, s in raw.items():
    s.index = pd.to_datetime(s.index)
    monthly[name] = s.resample("ME").last()

move_raw = pd.read_excel(MOVE_FILE, skiprows=2, header=None)
move = pd.DataFrame({
    "date":  pd.to_datetime(move_raw[2]),
    "close": move_raw[7].astype(float),
}).dropna().set_index("date").sort_index()
monthly["MOVE"] = move["close"].resample("ME").last()

spf = pd.read_csv(SURPRISE_FILE)
spf["observation_date"] = pd.to_datetime(spf["observation_date"]) + pd.offsets.MonthEnd(0)
spf = spf.set_index("observation_date")
for col in ["CPI_Pos_Z", "CPI_Neg_Z", "EMS_Pos_Z", "EMS_Neg_Z",
            "UNEMP_Pos_Z", "UNEMP_Neg_Z",
            "CPI_Surprise", "EMS_Surprise", "UNEMP_Surprise"]:
    monthly[col] = spf[col]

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
feat["CPI_pos_z"]   = monthly["CPI_Pos_Z"]
feat["CPI_neg_z"]   = monthly["CPI_Neg_Z"]
feat["EMS_pos_z"]   = monthly["EMS_Pos_Z"]
feat["EMS_neg_z"]   = monthly["EMS_Neg_Z"]
feat["UNEMP_pos_z"] = monthly["UNEMP_Pos_Z"]
feat["UNEMP_neg_z"] = monthly["UNEMP_Neg_Z"]

def signed_mom3(s):
    return np.sign(s).rolling(3).sum()
feat["CPI_mom3"]   = signed_mom3(monthly["CPI_Surprise"])
feat["EMS_mom3"]   = signed_mom3(monthly["EMS_Surprise"])
feat["UNEMP_mom3"] = signed_mom3(monthly["UNEMP_Surprise"])

feat["UNRATE_level"] = monthly["UNRATE"]
feat["M2_chg_1m"]    = monthly["M2SL"].diff()
feat["WTI_level"]    = monthly["WTISPLC"]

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


# =============================================================================
# 2. FIXED THRESHOLDS FROM IN-SAMPLE PREDICTIONS
# =============================================================================
sigma_insample = {
    "target_2s10s": float(pred_train["target_2s10s"].std()),
    "target_5s30s": float(pred_train["target_5s30s"].std()),
}

print("=" * 66)
print("IN-SAMPLE PREDICTION SIGMA (no look-ahead — set on training preds only)")
print("=" * 66)
for col, sig in sigma_insample.items():
    print(f"  {col}: sigma = {sig:.4f} ppt")


# =============================================================================
# 3. MONTHLY YIELD CHANGES FOR P&L
# =============================================================================
yields = pd.DataFrame({
    "2Y":  monthly["DGS2"],
    "5Y":  monthly["DGS5"],
    "10Y": monthly["DGS10"],
    "30Y": monthly["DGS30"],
})
yield_chg_bps = (yields.shift(-1) - yields) * 100


# =============================================================================
# 4. BACKTEST HELPER
# =============================================================================
def run_backtest(target_col, front_tenor, back_tenor):
    sigma = sigma_insample[target_col]

    front_dv01_per_1m = DV01_PER_1M[front_tenor]
    back_dv01_per_1m  = DV01_PER_1M[back_tenor]
    back_dv01_total   = BACK_LEG_NOTIONAL_M * back_dv01_per_1m      # $/bp
    front_notional_m  = back_dv01_total / front_dv01_per_1m
    front_dv01_total  = front_notional_m * front_dv01_per_1m

    print(f"\n{target_col} — DV01-neutral sizing (10M {back_tenor} back-leg):")
    print(f"  Back leg:  ${BACK_LEG_NOTIONAL_M}M {back_tenor}  → ${back_dv01_total:,}/bp")
    print(f"  Front leg: ${front_notional_m:.1f}M {front_tenor}  → ${front_dv01_total:,}/bp")
    print(f"  Slope P&L per 1bp steepening: ${2*back_dv01_total:,}/bp")

    bt = pd.DataFrame(index=pred_test.index)
    bt["predicted_ppt"] = pred_test[target_col]
    bt["realized_ppt"]  = y_test[target_col]
    bt["pred_abs_sigma"] = bt["predicted_ppt"].abs() / sigma

    # Tier assignment — highest threshold first
    bt["tier"] = "No trade"
    for tier_name, mult in sorted(TIER_MULTIPLES.items(),
                                  key=lambda kv: -kv[1]):
        mask = (bt["pred_abs_sigma"] >= mult) & (bt["tier"] == "No trade")
        bt.loc[mask, "tier"] = tier_name

    bt["trade_sign"] = np.sign(bt["predicted_ppt"])

    # Realized yield changes (bps) over the held month
    front_chg = yield_chg_bps[front_tenor].reindex(bt.index)
    back_chg  = yield_chg_bps[back_tenor].reindex(bt.index)

    # Steepener P&L = long front (profit from front yield fall) +
    #                 short back (profit from back yield rise)
    steepener_pnl = (-front_chg * front_dv01_total +
                      back_chg * back_dv01_total)
    bt["total_pnl"] = bt["trade_sign"] * steepener_pnl

    # Slope-only P&L isolates the curve move. Since legs are DV01-neutral,
    # a pure slope move (back_chg - front_chg bps) = total P&L.
    # Any residual is from static-DV01 approximation.
    realized_slope_bps = back_chg - front_chg
    bt["slope_pnl"] = bt["trade_sign"] * realized_slope_bps * back_dv01_total

    return bt, {
        "front_notional_m": front_notional_m,
        "back_notional_m":  BACK_LEG_NOTIONAL_M,
        "dv01_per_bp_per_leg": back_dv01_total,
    }


bt_2s10s, meta_2s10s = run_backtest("target_2s10s", "2Y", "10Y")
bt_5s30s, meta_5s30s = run_backtest("target_5s30s", "5Y", "30Y")


# =============================================================================
# 5. SUMMARY METRICS
# =============================================================================
def summarize(bt, label):
    print("\n" + "=" * 72)
    print(f"{label}  —  PERFORMANCE BY CONVICTION TIER")
    print("=" * 72)
    print(f"{'Tier':<18} {'N':>4} {'Hit%':>7} {'Avg $':>10} {'Total $':>13} "
          f"{'Max DD':>12}")
    print("-" * 72)

    # Tier 1 only, Tier 1+2, Tier 1+2+3 (cumulative tier definitions)
    tier_masks = {
        "Tier 1 (high)": bt["tier"] == "Tier 1 (high)",
        "Tier 2 (med)":  bt["tier"].isin(["Tier 1 (high)", "Tier 2 (med)"]),
        "Tier 3 (low)":  bt["tier"] != "No trade",
        "Always trade":  bt["total_pnl"].notna(),
    }

    for tier, mask in tier_masks.items():
        trades = bt[mask].dropna(subset=["total_pnl"])
        if len(trades) == 0:
            print(f"{tier:<18} {0:>4} {'--':>7} {'--':>10} {'--':>13} {'--':>12}")
            continue
        pnl = trades["total_pnl"]
        hit = (pnl > 0).mean()
        cum = pnl.cumsum()
        dd = float((cum - cum.cummax()).min())
        print(f"{tier:<18} {len(trades):>4} {hit:>6.1%} ${pnl.mean():>9,.0f} "
              f"${pnl.sum():>12,.0f} ${dd:>11,.0f}")

summarize(bt_2s10s, "2s10s")
summarize(bt_5s30s, "5s30s")


# =============================================================================
# 6. EQUITY CURVE PLOT
# =============================================================================
fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)

tier_colors = {"Tier 1 (high)": "#1f77b4",
               "Tier 2 (med)":  "#2ca02c",
               "Tier 3 (low)":  "#ff7f0e"}

for ax, bt, label in [(axes[0], bt_2s10s, "2s10s"),
                      (axes[1], bt_5s30s, "5s30s")]:
    # Always-trade line
    always_pnl = bt["total_pnl"].fillna(0)
    ax.plot(always_pnl.index, always_pnl.cumsum(),
            label=f"Always trade (n={bt['total_pnl'].notna().sum()})",
            color="gray", linewidth=1.2, alpha=0.6)

    # Tier lines (cumulative: tier 3 includes all, tier 2 includes 1+2, tier 1 only)
    for tier, color in tier_colors.items():
        if tier == "Tier 1 (high)":
            mask = bt["tier"] == "Tier 1 (high)"
        elif tier == "Tier 2 (med)":
            mask = bt["tier"].isin(["Tier 1 (high)", "Tier 2 (med)"])
        else:
            mask = bt["tier"] != "No trade"
        n = int(mask.sum())
        tier_pnl = bt["total_pnl"].where(mask, 0).fillna(0)
        ax.plot(tier_pnl.index, tier_pnl.cumsum(),
                label=f"{tier} (n={n})",
                color=color, linewidth=1.8)

    ax.axhline(0, color="black", linewidth=0.6, alpha=0.5)
    ax.set_title(f"{label} — Cumulative P&L by conviction tier "
                 f"(DV01-neutral, 10M {label[-3:]} back-leg)")
    ax.set_ylabel("Cumulative P&L ($)")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x/1000:,.0f}K"))

axes[-1].set_xlabel("Date")
plt.tight_layout()
plt.savefig("backtest_equity_curves.png", dpi=130)
plt.close()


# =============================================================================
# 7. TRADE LOGS
# =============================================================================
for name, bt in [("2s10s", bt_2s10s), ("5s30s", bt_5s30s)]:
    log = bt[bt["tier"] != "No trade"].copy()
    log = log[["predicted_ppt", "realized_ppt", "pred_abs_sigma",
               "tier", "trade_sign", "slope_pnl", "total_pnl"]]
    log.to_csv(f"backtest_trades_{name}.csv")

print("\nSaved: backtest_equity_curves.png, "
      "backtest_trades_2s10s.csv, backtest_trades_5s30s.csv")
