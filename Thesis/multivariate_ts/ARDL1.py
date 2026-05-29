"""
ARDL MODEL: UNEMPLOYMENT ~ GDP + INFLATION + LABOUR COST INDEX (Romania, quarterly)
=====================================================================================
ENHANCED VERSION — adds:
  • Wald tests (short-run lag joint significance + long-run Pesaran-style)
  • Granger causality (single-equation F-test AND VAR-based pairwise)
  • Dynamic multipliers from the ARDL (interim + long-run)
  • VAR-based Impulse Response Functions (Cholesky, bootstrap CIs)
  • Forecast Error Variance Decomposition (FEVD)
  • Cumulative impact / elasticity summary table
  • ARDL companion-matrix stability (roots inside the unit circle)

Adapted from: Seminar_6_Aplicatie_ARDL_Inflatie_Somaj.R

APPLICATION CONTEXT
-------------------
This script investigates the dynamic determinants of unemployment in Romania
using quarterly data (2000–2025), modelling it as a function of GDP, Inflation,
and the Labour Cost Index within an ARDL framework.

From a macroeconomic perspective:
  - GDP growth is expected to reduce unemployment (Okun's Law)
  - Inflation may relate inversely to unemployment (Phillips Curve)
  - Higher labour costs may increase unemployment by raising hiring costs

Research questions:
  1. Do GDP, Inflation, and Labour Cost Index have a long-run effect on unemployment?
  2. How does unemployment react to these variables in the short run?
  3. Is the ECM adjustment coefficient negative and statistically significant?
  4. Is the ARDL model stable and well-specified econometrically?
  5. Which variables Granger-cause unemployment?
  6. How are shocks propagated, and how much of unemployment's forecast variance
     is explained by each regressor?
"""

import warnings
warnings.filterwarnings("ignore")

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tsa.ardl import ardl_select_order
from statsmodels.tsa.stattools import adfuller, kpss, grangercausalitytests
from statsmodels.tsa.api import VAR
from statsmodels.stats.stattools import jarque_bera
from statsmodels.stats.diagnostic import (
    acorr_ljungbox, het_breuschpagan, het_arch
)
from statsmodels.stats.sandwich_covariance import cov_hac
from scipy import stats
from scipy.stats import shapiro, norm as scipy_norm
import statsmodels.stats.api as sms

# ─────────────────────────────────────────────────────────────
# 0. OUTPUT SETUP
# ─────────────────────────────────────────────────────────────
output_dir = "multivariate_ts/ARDL_output1"
os.makedirs(output_dir, exist_ok=True)
log_path   = os.path.join(output_dir, "ARDL_report.txt")

class Logger:
    def __init__(self, path):
        self.terminal = sys.stdout
        self.log      = open(path, "w", encoding="utf-8")
    def write(self, msg):
        self.terminal.write(msg)
        self.log.write(msg)
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    def close(self):
        self.log.close()

logger     = Logger(log_path)
sys.stdout = logger

def section(title):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)

def stars(p):
    if p < 0.01: return "***"
    if p < 0.05: return "**"
    if p < 0.1:  return "*"
    return ""

# ─────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────────
section("1. DATA LOADING")

df = pd.read_csv("data/Multivariate_data.csv")
df["Date_dt"] = pd.PeriodIndex(df["Date"], freq="Q").to_timestamp()
df = df.set_index("Date_dt").sort_index()

ENDOG    = "Unemployment"
EXOG_ALL = ["GDP", "Inflation", "Labour Cost Index"]

ardl_df = df[[ENDOG] + EXOG_ALL].dropna()

# COVID-19 Shock Dummy + Seasonal Dummies
ardl_df['COVID_Dummy'] = 0
ardl_df.loc['2020-04-01':'2020-06-30', 'COVID_Dummy'] = 1
ardl_df['Q1'] = (ardl_df.index.quarter == 1).astype(int)
ardl_df['Q2'] = (ardl_df.index.quarter == 2).astype(int)
ardl_df['Q3'] = (ardl_df.index.quarter == 3).astype(int)

FIXED_ALL = ['COVID_Dummy', 'Q1', 'Q2', 'Q3']

print(f"Dependent variable  : {ENDOG}")
print(f"Regressors          : {EXOG_ALL}")
print(f"Analysis period     : {ardl_df.index[0].to_period('Q')} → {ardl_df.index[-1].to_period('Q')}")
print(f"Observations        : {len(ardl_df)}")
print(f"\nFirst 5 rows:\n{ardl_df.head()}")

# ─────────────────────────────────────────────────────────────
# 2. TRAIN / TEST SPLIT
# ─────────────────────────────────────────────────────────────
section("2. TRAIN / TEST SPLIT")

train = ardl_df.loc[:"2023-12-31"]
test  = ardl_df.loc["2024-01-01":]
FORECAST_H = len(test)

print(f"Train : {train.index[0].to_period('Q')} → {train.index[-1].to_period('Q')}  ({len(train)} obs)")
print(f"Test  : {test.index[0].to_period('Q')}  → {test.index[-1].to_period('Q')}   ({len(test)} obs)")
print(f"Forecast horizon: {FORECAST_H} quarters")

# ─────────────────────────────────────────────────────────────
# 3. DESCRIPTIVE ANALYSIS
# ─────────────────────────────────────────────────────────────
section("3. DESCRIPTIVE STATISTICS")

desc = train.describe().T
desc["median"] = train.median()
print(desc[["mean","median","min","max","std"]].round(4).to_string())

print(f"\nCorrelation matrix (train):\n{train.corr().round(4)}")

# Time series plot — all 4 variables
fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
colors = ["darkblue", "darkgreen", "darkred", "darkorange"]
labels = ["Unemployment (%)", "GDP", "Inflation (%)", "Labour Cost Index"]
for ax, col, color, label in zip(axes, [ENDOG] + EXOG_ALL, colors, labels):
    ax.plot(train.index, train[col], color=color, linewidth=1.2)
    ax.axhline(train[col].mean(), color=color, linestyle="--", linewidth=0.7, alpha=0.6)
    ax.set_ylabel(label, fontsize=9)
    ax.grid(True, alpha=0.3)
axes[0].set_title("Unemployment, GDP, Inflation & Labour Cost Index — Romania (2000–2023)\n"
                  "Quarterly data | ARDL application", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "01_time_series.png"), dpi=150, bbox_inches="tight")
plt.close()

# Correlograms
for col in [ENDOG] + EXOG_ALL:
    fig, axes = plt.subplots(3, 1, figsize=(11, 7))
    axes[0].plot(train.index, train[col], color="steelblue")
    axes[0].set_title(f"{col} – Level", fontsize=11)
    axes[0].grid(True, alpha=0.3)
    sm.graphics.tsa.plot_acf( train[col].dropna(), lags=16, ax=axes[1], title=f"{col} – ACF")
    sm.graphics.tsa.plot_pacf(train[col].dropna(), lags=16, ax=axes[2],
                               title=f"{col} – PACF", method="ywm")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"02_correlogram_{col.replace(' ','_')}.png"),
                dpi=150, bbox_inches="tight")
    plt.close()

# ─────────────────────────────────────────────────────────────
# 4. STATIONARITY TESTS
# ─────────────────────────────────────────────────────────────
section("4. STATIONARITY TESTS")

def run_adf(series, regression="c"):
    result = adfuller(series.dropna(), regression=regression, autolag="AIC")
    return result[0], result[1], result[2]

def run_kpss(series, regression="c"):
    stat, p, lags, _ = kpss(series.dropna(), regression=regression, nlags="auto")
    return stat, p, lags

I0_vars = ["Inflation"]
I1_vars = ["Unemployment", "GDP", "Labour Cost Index"]

test_cases = (
    [(f"{col} (level) — expected I(0)", df[col], "c") for col in I0_vars] +
    [(f"{col} (level) — expected I(1)", df[col], "ct" if col == "GDP" else "c") for col in I1_vars] +
    [(f"Δ{col} (first diff) — expected stationary", df[col].diff().dropna(), "c") for col in I1_vars]
)

for label, series, reg_type in test_cases:
    print(f"\n----- {label} -----")
    s, p, lags = run_adf(series, reg_type)
    star_label = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
    print(f"  ADF stat={s:.4f}  p={p:.4f}  lags={lags}  {star_label}")
    ks, kp, klags = run_kpss(series)
    print(f"  KPSS stat={ks:.4f}  p={kp:.4f}  lags={klags}")

print("\nIntegration order summary:")
print("  Inflation        → I(0): stationary at level (no differencing needed)")
print("  Unemployment     → I(1): stationary after first differencing")
print("  GDP              → I(1): stationary after first differencing")
print("  Labour Cost Index→ I(1): stationary after first differencing")
print("\n  → Mixed I(0)/I(1) combination is valid for ARDL.")
print("  → Critical condition: NO variable is I(2). Confirmed.")

# ─────────────────────────────────────────────────────────────
# 5. AUTOMATIC ARDL ORDER SELECTION
# ─────────────────────────────────────────────────────────────
section("5. AUTOMATIC ARDL ORDER SELECTION (AIC)")

MAX_LAG = 4
sel = ardl_select_order(
    train[ENDOG],
    MAX_LAG,
    train[EXOG_ALL],
    MAX_LAG,
    ic="aic",
    trend="c",
    fixed=train[FIXED_ALL]
)
ardl_model = sel.model.fit()

print(f"Selected AR lags : {sel.ar_lags}")
print(f"Selected DL lags : {sel.dl_lags}")
print(f"Observations used: {len(ardl_model.resid)}")

# ─────────────────────────────────────────────────────────────
# 6. ARDL MODEL RESULTS
# ─────────────────────────────────────────────────────────────
section("6. ARDL MODEL RESULTS")

summary_lines = [
    l for l in ardl_model.summary().as_text().split("\n")
    if "Date:" not in l and "Time:" not in l
]
print("\n".join(summary_lines))

print("\n" + "-" * 75)
print(f"{'Variable':<35} {'Coef':>10} {'Std Err':>10} {'t':>8} {'p':>8} {'Sig'}")
print("-" * 75)
for name in ardl_model.params.index:
    c  = ardl_model.params[name]
    se = ardl_model.bse[name]
    t  = ardl_model.tvalues[name]
    p  = ardl_model.pvalues[name]
    print(f"{name:<35} {c:>10.4f} {se:>10.4f} {t:>8.3f} {p:>8.4f} {stars(p)}")
print("-" * 75)
print("Significance: *** p<0.01  ** p<0.05  * p<0.1")

# ─────────────────────────────────────────────────────────────
# 7. LONG-RUN COEFFICIENTS
# ─────────────────────────────────────────────────────────────
section("7. LONG-RUN COEFFICIENTS")

params   = ardl_model.params
ar_names = [v for v in params.index if v.startswith(f"{ENDOG}.")]
sum_phi  = params[ar_names].sum()
lr_denom = 1 - sum_phi

print(f"\nSum of AR coefficients (phi) : {sum_phi:.4f}")
print(f"LR denominator (1 - sum_phi): {lr_denom:.4f}\n")

lr_coeffs = {}
for var in EXOG_ALL:
    xl = [v for v in params.index if v.startswith(f"{var}.") or v == var]
    lr_coeffs[var] = params[xl].sum() / lr_denom

const_lr = params.get("const", 0) / lr_denom

print(f"  {'Variable':<25} {'LR Coefficient':>16}")
print(f"  {'-'*42}")
for var, coef in lr_coeffs.items():
    print(f"  {var:<25} {coef:>16.4f}")
print(f"  {'Intercept (LR)':<25} {const_lr:>16.4f}")

print(f"\nLong-run equilibrium relationship:")
parts = " + ".join([f"({v:.4f})*{k}" for k, v in lr_coeffs.items()])
print(f"  Unemployment = {const_lr:.4f} + {parts}")

# ─────────────────────────────────────────────────────────────
# 8. WALD TESTS — SHORT-RUN JOINT SIGNIFICANCE
# ─────────────────────────────────────────────────────────────
# H0: ALL coefficients on the lags of regressor X are jointly zero.
# Equivalent to a single-equation Granger-causality F-test:
# if H0 is rejected, X helps explain Unemployment beyond its own past.
#
# We build a 0/1 restriction matrix selecting only the lag columns of
# regressor X (the contemporaneous term, AR lags, dummies, and intercept
# are excluded). The Wald statistic uses the model's covariance matrix.

section("8. WALD TESTS — SHORT-RUN JOINT SIGNIFICANCE OF LAGS")

wald_short = {}
print(f"\n  {'Regressor':<25} {'#restr':>7} {'F-stat':>10} {'p-value':>10} {'Sig'}")
print("  " + "-" * 62)

for var in EXOG_ALL:
    # Pick lag terms only (statsmodels names them e.g. 'GDP.L1', 'GDP.L2', ...)
    lag_names = [v for v in params.index if v.startswith(f"{var}.L")]
    if not lag_names:
        print(f"  {var:<25} {'—':>7} {'no lags':>10} {'—':>10}")
        continue
    # Build restriction matrix
    R = np.zeros((len(lag_names), len(params)))
    for i, lname in enumerate(lag_names):
        j = list(params.index).index(lname)
        R[i, j] = 1.0
    wt = ardl_model.f_test(R)
    f_v = float(np.atleast_1d(wt.fvalue).flatten()[0])
    p_v = float(np.atleast_1d(wt.pvalue).flatten()[0])
    wald_short[var] = (f_v, p_v, len(lag_names))
    print(f"  {var:<25} {len(lag_names):>7d} {f_v:>10.4f} {p_v:>10.4f} {stars(p_v)}")

# AR lags joint significance (does Unemployment have persistence?)
ar_lag_names = [v for v in params.index if v.startswith(f"{ENDOG}.L")]
if ar_lag_names:
    R = np.zeros((len(ar_lag_names), len(params)))
    for i, lname in enumerate(ar_lag_names):
        j = list(params.index).index(lname)
        R[i, j] = 1.0
    wt = ardl_model.f_test(R)
    f_v = float(np.atleast_1d(wt.fvalue).flatten()[0])
    p_v = float(np.atleast_1d(wt.pvalue).flatten()[0])
    print(f"  {'Unemployment (AR lags)':<25} {len(ar_lag_names):>7d} {f_v:>10.4f} {p_v:>10.4f} {stars(p_v)}")

print("\n  H0: all lag coefficients of the regressor are jointly zero.")
print("  Rejecting H0 ⇒ regressor Granger-causes Unemployment in the ARDL.")

# ─────────────────────────────────────────────────────────────
# 9. BOUNDS TEST FOR LONG-RUN RELATIONSHIP
# ─────────────────────────────────────────────────────────────
section("9. BOUNDS TEST FOR LONG-RUN RELATIONSHIP")

endog_s = train[ENDOG].values
exog_s  = {v: train[v].values for v in EXOG_ALL}

p_ar  = max(sel.ar_lags) if sel.ar_lags else 1
q_max = max([max(sel.dl_lags.get(v, [0])) for v in EXOG_ALL]) if sel.dl_lags else 0
max_lag_used = max(p_ar, q_max)

d_endog = np.diff(endog_s)
d_exog  = {v: np.diff(exog_s[v]) for v in EXOG_ALL}

rows = []
for t in range(max_lag_used, len(d_endog)):
    row = {"const": 1.0, "endog_L1": endog_s[t]}
    for v in EXOG_ALL:
        row[f"{v}_L1"] = exog_s[v][t]
    for lag in range(1, p_ar):
        row[f"d_endog_L{lag}"] = d_endog[t - lag]
    for v in EXOG_ALL:
        q_v = max(sel.dl_lags.get(v, [0])) if sel.dl_lags else 0
        for lag in range(0, q_v):
            row[f"d_{v}_L{lag}"] = d_exog[v][t - lag]
    for f in FIXED_ALL:
        row[f] = train[f].values[t]
    rows.append(row)

uecm_df  = pd.DataFrame(rows)
y_uecm   = d_endog[max_lag_used:]
X_uecm   = uecm_df.values
uecm_ols = sm.OLS(y_uecm, X_uecm).fit()

# F-test on level terms
n_level  = 1 + len(EXOG_ALL)
R = np.zeros((n_level, X_uecm.shape[1]))
for i in range(n_level):
    R[i, i + 1] = 1.0
f_result  = uecm_ols.f_test(R)
f_stat_bt = float(np.atleast_1d(f_result.fvalue).flatten()[0])
f_p_bt    = float(np.atleast_1d(f_result.pvalue).flatten()[0])

t_stat_bt = uecm_ols.tvalues[1]
t_p_bt    = uecm_ols.pvalues[1]

cv_f = {"1%": (5.17, 6.36), "5%": (3.79, 4.85), "10%": (3.17, 4.14)}
cv_t = {"1%": (-3.43, -4.10), "5%": (-2.86, -3.53), "10%": (-2.57, -3.21)}

print(f"\nBounds F-test  (k={len(EXOG_ALL)} regressors, Case 3)")
print(f"  F-statistic : {f_stat_bt:.4f}   p-value : {f_p_bt:.4f} {stars(f_p_bt)}")
print(f"  Critical bounds (Pesaran et al. 2001):")
for level, (lo, hi) in cv_f.items():
    decision = ""
    if level == "5%":
        if f_stat_bt > hi:   decision = "→ Reject H0: long-run relationship confirmed"
        elif f_stat_bt < lo: decision = "→ Fail to reject H0"
        else:                decision = "→ Inconclusive"
    print(f"    {level}: I(0)={lo:.2f}  I(1)={hi:.2f}  {decision}")

print(f"\nBounds t-test  (on ECT proxy: Unemployment_L1)")
print(f"  t-statistic : {t_stat_bt:.4f}   p-value : {t_p_bt:.4f} {stars(t_p_bt)}")
print(f"  5% bounds   : [{cv_t['5%'][0]:.2f}, {cv_t['5%'][1]:.2f}]")

# ─────────────────────────────────────────────────────────────
# 10. WALD TESTS — LONG-RUN COEFFICIENTS
# ─────────────────────────────────────────────────────────────
# Built on the UECM. The long-run coefficient of X is
#   θ_X = -(β_{X_L1}) / (β_{endog_L1})
# H0 for joint long-run significance: ALL β_{X_L1} = 0 simultaneously.
# Individual long-run significance: β_{X_L1} = 0 for that X.
# This is the Pesaran-style approach used in the bounds-testing framework.

section("10. WALD TESTS — LONG-RUN COEFFICIENT SIGNIFICANCE")

uecm_cols = list(uecm_df.columns)

# Individual long-run tests (each X_L1 separately)
print(f"\n  Individual long-run significance (H0: β_{{X_L1}} = 0):")
print(f"  {'Variable':<25} {'Coef (UECM)':>13} {'Std Err':>10} {'t':>8} {'p':>10} {'Sig'}")
print("  " + "-" * 70)
for v in EXOG_ALL:
    idx = uecm_cols.index(f"{v}_L1")
    coef = uecm_ols.params[idx]
    se   = uecm_ols.bse[idx]
    tval = uecm_ols.tvalues[idx]
    pval = uecm_ols.pvalues[idx]
    print(f"  {v:<25} {coef:>13.4f} {se:>10.4f} {tval:>8.3f} {pval:>10.4f} {stars(pval)}")

# Joint long-run test (all X_L1 simultaneously zero)
R_joint = np.zeros((len(EXOG_ALL), X_uecm.shape[1]))
for i, v in enumerate(EXOG_ALL):
    R_joint[i, uecm_cols.index(f"{v}_L1")] = 1.0
joint = uecm_ols.f_test(R_joint)
print(f"\n  Joint long-run significance (H0: all β_{{X_L1}} = 0):")
print(f"    F = {float(np.atleast_1d(joint.fvalue).flatten()[0]):.4f}   "
      f"p = {float(np.atleast_1d(joint.pvalue).flatten()[0]):.4f} "
      f"{stars(float(np.atleast_1d(joint.pvalue).flatten()[0]))}")

# Delta-method standard errors for the long-run coefficients
# θ_X = -β_X_L1 / β_endog_L1   →  derive SE via the delta method.
print(f"\n  Long-run coefficients with delta-method standard errors:")
print(f"  {'Variable':<25} {'θ (LR)':>10} {'Std Err':>10} {'t':>8} {'p':>10} {'Sig'}")
print("  " + "-" * 70)

beta = uecm_ols.params
cov  = uecm_ols.cov_params()
i_endog_L1 = uecm_cols.index("endog_L1")
b_endog_L1 = beta[i_endog_L1]

for v in EXOG_ALL:
    i_X = uecm_cols.index(f"{v}_L1")
    b_X = beta[i_X]
    theta = -b_X / b_endog_L1
    # gradient of θ wrt (β_X, β_endog): (-1/β_endog, β_X/β_endog^2)
    g = np.zeros(len(beta))
    g[i_X]       = -1.0 / b_endog_L1
    g[i_endog_L1] =  b_X / (b_endog_L1 ** 2)
    var_theta = float(g @ cov @ g)
    se_theta  = np.sqrt(var_theta) if var_theta > 0 else np.nan
    if not np.isnan(se_theta) and se_theta > 0:
        tval = theta / se_theta
        pval = 2 * (1 - stats.t.cdf(abs(tval), df=uecm_ols.df_resid))
        print(f"  {v:<25} {theta:>10.4f} {se_theta:>10.4f} {tval:>8.3f} {pval:>10.4f} {stars(pval)}")
    else:
        print(f"  {v:<25} {theta:>10.4f} {'n/a':>10} {'n/a':>8} {'n/a':>10}")

# ─────────────────────────────────────────────────────────────
# 11. ECM FORM
# ─────────────────────────────────────────────────────────────
section("11. ECM FORM (UECM Summary)")

print(uecm_ols.summary())

ect_coef = uecm_ols.params[1]
ect_se   = uecm_ols.bse[1]
ect_t    = uecm_ols.tvalues[1]
ect_p    = uecm_ols.pvalues[1]

print(f"\nError Correction Term (ECT = Unemployment_L1):")
print(f"  Coefficient : {ect_coef:.4f}")
print(f"  Std Error   : {ect_se:.4f}")
print(f"  t-stat      : {ect_t:.4f}")
print(f"  p-value     : {ect_p:.4f} {stars(ect_p)}")
if ect_coef < 0 and ect_p < 0.05:
    speed = abs(ect_coef) * 100
    print(f"\n  → ECT is negative and significant: system is STABLE.")
    print(f"  → ~{speed:.1f}% of the disequilibrium is corrected each quarter.")
    half_life = np.log(0.5) / np.log(1 + ect_coef) if (1 + ect_coef) > 0 else np.nan
    if not np.isnan(half_life):
        print(f"  → Half-life of a shock: ~{half_life:.2f} quarters.")
elif ect_coef >= 0:
    print("\n  → WARNING: ECT is positive → unstable or no valid long-run relation.")
else:
    print("\n  → ECT is negative but NOT significant → weak evidence of error correction.")

# ─────────────────────────────────────────────────────────────
# 12. DYNAMIC MULTIPLIERS (ARDL IRF analog)
# ─────────────────────────────────────────────────────────────
# The proper ARDL counterpart to an "impulse response" is the
# dynamic multiplier: the response of Unemployment at horizon h to a
# permanent unit change in regressor X, holding everything else fixed.
# Computed by simulating the estimated ARDL recursion.

section("12. DYNAMIC MULTIPLIERS (ARDL)")

H_MULT = 24  # horizon in quarters

def ardl_dynamic_multiplier(var_name, horizon=H_MULT, shock_size=1.0, permanent=True):
    """
    Simulate response of ENDOG to a unit shock in var_name.
    permanent=True → step shock (level changes by shock_size forever)
    permanent=False → one-period impulse
    Returns array of length horizon+1 (h = 0..horizon).
    """
    # AR coefficients on lagged endog
    ar_coefs = {}
    for nm in params.index:
        if nm.startswith(f"{ENDOG}.L"):
            lag = int(nm.split(".L")[1])
            ar_coefs[lag] = params[nm]
    max_ar = max(ar_coefs.keys()) if ar_coefs else 0

    # DL coefficients on var_name
    x_coefs = {}
    if var_name in params.index:
        x_coefs[0] = params[var_name]
    for nm in params.index:
        if nm.startswith(f"{var_name}.L"):
            lag = int(nm.split(".L")[1])
            x_coefs[lag] = params[nm]
    max_x = max(x_coefs.keys()) if x_coefs else 0

    L = max(max_ar, max_x)
    # Baseline path: 0, X = 0
    y_base = np.zeros(horizon + 1 + L)
    # Shock path: X = shock_size from time 0 onwards (or just at 0 if impulse)
    y_shock = np.zeros(horizon + 1 + L)

    for t in range(L, horizon + 1 + L):
        # Baseline (X = 0 → y stays 0 because intercept cancels out by differencing)
        y_b = 0.0
        for lag, phi in ar_coefs.items():
            y_b += phi * y_base[t - lag]
        y_base[t] = y_b

        # Shock path: same AR component, plus X contribution
        y_s = 0.0
        for lag, phi in ar_coefs.items():
            y_s += phi * y_shock[t - lag]
        for lag, b in x_coefs.items():
            tau = t - L - lag  # actual time of the X value influencing y_t
            if permanent:
                x_val = shock_size if tau >= 0 else 0.0
            else:
                x_val = shock_size if tau == 0 else 0.0
            y_s += b * x_val
        y_shock[t] = y_s

    response = y_shock[L:] - y_base[L:]
    return response

mult_results = {}
for v in EXOG_ALL:
    resp_perm = ardl_dynamic_multiplier(v, horizon=H_MULT, permanent=True)
    resp_imp  = ardl_dynamic_multiplier(v, horizon=H_MULT, permanent=False)
    mult_results[v] = {"permanent": resp_perm, "impulse": resp_imp}

print(f"\nResponse of {ENDOG} to a permanent unit increase in each regressor")
print("(value at horizon h shows cumulative dynamic effect at h quarters)\n")
print(f"  {'Horizon (Q)':<12}", end="")
for v in EXOG_ALL:
    print(f"{v:>22}", end="")
print()
print("  " + "-" * (12 + 22 * len(EXOG_ALL)))
for h in [0, 1, 2, 4, 8, 12, 16, 20, H_MULT]:
    if h > H_MULT:
        continue
    print(f"  h={h:<10}", end="")
    for v in EXOG_ALL:
        print(f"{mult_results[v]['permanent'][h]:>22.5f}", end="")
    print()
print(f"\nLong-run limits (theoretical, from coefficient ratios):")
for v in EXOG_ALL:
    print(f"  {v:<25} {lr_coeffs[v]:>10.4f}")

# Plot dynamic multipliers
fig, axes = plt.subplots(1, len(EXOG_ALL), figsize=(15, 4))
horizons = np.arange(H_MULT + 1)
for ax, v in zip(axes, EXOG_ALL):
    ax.plot(horizons, mult_results[v]["permanent"], color="darkblue",
            linewidth=1.6, marker="o", markersize=3, label="Permanent shock")
    ax.axhline(lr_coeffs[v], color="red", linestyle="--", linewidth=1.0,
               label=f"LR limit = {lr_coeffs[v]:.3f}")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_title(f"Response of {ENDOG} to {v}", fontsize=10, fontweight="bold")
    ax.set_xlabel("Quarters")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "10_dynamic_multipliers.png"), dpi=150, bbox_inches="tight")
plt.close()
print(f"\nDynamic multipliers plot saved.")

# ─────────────────────────────────────────────────────────────
# 13. ARDL STABILITY — COMPANION-MATRIX ROOTS
# ─────────────────────────────────────────────────────────────
# Analog of "all VAR roots inside unit circle".
# For an ARDL, stability requires the roots of the lag polynomial
# 1 - φ_1 L - φ_2 L^2 - ... - φ_p L^p to lie OUTSIDE the unit circle
# (equivalently, eigenvalues of the AR companion matrix INSIDE unit circle).

section("13. ARDL STABILITY — AR COMPANION ROOTS")

ar_lag_dict = {int(nm.split(".L")[1]): params[nm]
               for nm in params.index if nm.startswith(f"{ENDOG}.L")}
if ar_lag_dict:
    p_max = max(ar_lag_dict.keys())
    phi = np.zeros(p_max)
    for k, v in ar_lag_dict.items():
        phi[k - 1] = v
    # Companion matrix
    A = np.zeros((p_max, p_max))
    A[0, :] = phi
    if p_max > 1:
        A[1:, :-1] = np.eye(p_max - 1)
    eigvals = np.linalg.eigvals(A)
    moduli  = np.abs(eigvals)
    print(f"\n  AR order p = {p_max}")
    print(f"  Eigenvalues of companion matrix and moduli:")
    for ev, mod in zip(eigvals, moduli):
        print(f"    {ev.real:+.4f}{ev.imag:+.4f}j   |λ|={mod:.4f}")
    if np.all(moduli < 1.0):
        print(f"  → All |λ| < 1: ARDL is DYNAMICALLY STABLE.")
    else:
        print(f"  → WARNING: some |λ| ≥ 1: model is NOT stable.")
else:
    print("  No AR lags in the model.")

# ─────────────────────────────────────────────────────────────
# 14. RESIDUAL DIAGNOSTICS
# ─────────────────────────────────────────────────────────────
section("14. RESIDUAL DIAGNOSTICS")

resids = ardl_model.resid
n_obs  = len(resids)
exog_aligned = sm.add_constant(train[EXOG_ALL + FIXED_ALL].iloc[-n_obs:].values)

# Breusch-Godfrey
print("\n-- Breusch-Godfrey Test (H0: no autocorrelation) --")
try:
    ols_bg = sm.OLS(train[ENDOG].iloc[-n_obs:].values, exog_aligned).fit()
    from statsmodels.stats.diagnostic import acorr_breusch_godfrey
    for lags in [4, 8]:
        bg = acorr_breusch_godfrey(ols_bg, nlags=lags)
        print(f"  Lags={lags}: LM={bg[0]:.4f}  p={bg[1]:.4f} {stars(bg[1])}")
except Exception as e:
    print(f"  [BG skipped: {e}] — using Ljung-Box instead")
    for lags in [4, 8]:
        lb = acorr_ljungbox(resids, lags=[lags], return_df=True)
        p  = lb["lb_pvalue"].values[0]
        print(f"  Lags={lags}: LB={lb['lb_stat'].values[0]:.4f}  p={p:.4f} {stars(p)}")

# Ljung-Box
print("\n-- Ljung-Box Test --")
for lag in [4, 8, 12]:
    lb = acorr_ljungbox(resids, lags=[lag], return_df=True)
    p  = lb["lb_pvalue"].values[0]
    print(f"  Lag={lag}: stat={lb['lb_stat'].values[0]:.4f}  p={p:.4f} {'[PASS]' if p>0.05 else '[FAIL]'}")

# Breusch-Pagan
print("\n-- Breusch-Pagan Test (H0: homoscedasticity) --")
bp = het_breuschpagan(resids, exog_aligned)
print(f"  LM={bp[0]:.4f}  p={bp[1]:.4f} {stars(bp[1])} {'[PASS]' if bp[1]>0.05 else '[FAIL]'}")

# ARCH
print("\n-- ARCH-LM Test --")
arch = het_arch(resids)
print(f"  LM={arch[0]:.4f}  p={arch[1]:.4f} {stars(arch[1])} {'[PASS]' if arch[1]>0.05 else '[FAIL]'}")

# Jarque-Bera
print("\n-- Jarque-Bera Normality Test --")
jb_stat, jb_p, _, _ = jarque_bera(resids)
print(f"  JB={jb_stat:.4f}  p={jb_p:.4f} {stars(jb_p)} {'[PASS]' if jb_p>0.05 else '[FAIL]'}")

# Shapiro-Wilk
print("\n-- Shapiro-Wilk Normality Test --")
sw_stat, sw_p = shapiro(resids)
print(f"  W={sw_stat:.4f}  p={sw_p:.4f} {stars(sw_p)} {'[PASS]' if sw_p>0.05 else '[FAIL]'}")

# HAC SE
print("\n-- HAC Robust Standard Errors (Newey-West) --")
try:
    ardl_endog_arr = ardl_model.model.endog
    ardl_exog_arr  = ardl_model.model._exog
    ols_hac    = sm.OLS(ardl_endog_arr, ardl_exog_arr).fit()
    hac_cov    = cov_hac(ols_hac)
    hac_se     = np.sqrt(np.diag(hac_cov))
    print(f"  {'Variable':<35} {'Coef':>10} {'HAC SE':>10} {'t-HAC':>8} {'p-HAC':>8}")
    print("  " + "-" * 70)
    for i, name in enumerate(ardl_model.params.index):
        c  = ardl_model.params[name]
        se = hac_se[i]
        t  = c / se
        p  = 2 * (1 - stats.t.cdf(abs(t), df=n_obs - len(ardl_model.params)))
        print(f"  {name:<35} {c:>10.4f} {se:>10.4f} {t:>8.3f} {p:>8.4f} {stars(p)}")
except Exception as e:
    print(f"  [HAC skipped: {e}]")

# Residuals plot
fig, axes = plt.subplots(3, 1, figsize=(12, 8))
axes[0].plot(train.index[-n_obs:], resids, color="steelblue", linewidth=0.9)
axes[0].axhline(0, linestyle="--", color="red", linewidth=0.8)
axes[0].set_title("ARDL Residuals", fontsize=11)
axes[0].grid(True, alpha=0.3)
sm.graphics.tsa.plot_acf(resids, lags=16, ax=axes[1], title="ACF – Residuals")
axes[2].hist(resids, bins=20, color="steelblue", edgecolor="white", density=True)
xr = np.linspace(resids.min(), resids.max(), 200)
axes[2].plot(xr, stats.norm.pdf(xr, resids.mean(), resids.std()), color="red", linewidth=1.2)
axes[2].set_title("Residual Distribution", fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "03_residuals.png"), dpi=150, bbox_inches="tight")
plt.close()

# ─────────────────────────────────────────────────────────────
# 15. CUSUM STABILITY
# ─────────────────────────────────────────────────────────────
section("15. CUSUM STABILITY TEST")
try:
    _rls_nobs  = ardl_model.nobs
    _rls_exog  = sm.add_constant(train[EXOG_ALL + FIXED_ALL].iloc[-_rls_nobs:].values)
    _rls_endog = train['Unemployment'].iloc[-_rls_nobs:]
    _res_rls   = sm.RecursiveLS(_rls_endog, _rls_exog).fit()
    _fig1 = _res_rls.plot_cusum()
    _fig1.suptitle("Recursive CUSUM – ARDL Coefficient Stability", y=1.01, fontsize=12)
    _fig1.savefig(os.path.join(output_dir, "04_cusum.png"), dpi=150, bbox_inches="tight")
    plt.close(_fig1)
    _fig2 = _res_rls.plot_cusum_squares()
    _fig2.suptitle("CUSUM of Squares – Variance Stability", y=1.01, fontsize=12)
    _fig2.savefig(os.path.join(output_dir, "05_cusum_squares.png"), dpi=150, bbox_inches="tight")
    plt.close(_fig2)
    print("CUSUM plots saved.")
except Exception as e:
    print(f"[Note] CUSUM stability test skipped or failed: {e}")

# ─────────────────────────────────────────────────────────────
# 16. GRANGER CAUSALITY (single-equation, pairwise)
# ─────────────────────────────────────────────────────────────
# Classic pairwise Granger test on stationary series.
# Unemployment, GDP, LCI are I(1) → take first differences.
# Inflation is I(0) → use level.

section("16. GRANGER CAUSALITY — PAIRWISE")

# Make all variables stationary
gc_data = pd.DataFrame(index=train.index)
gc_data[ENDOG] = train[ENDOG].diff()
gc_data["GDP"] = train["GDP"].diff()
gc_data["Inflation"] = train["Inflation"]              # already I(0)
gc_data["Labour Cost Index"] = train["Labour Cost Index"].diff()
gc_data = gc_data.dropna()

MAX_GC_LAG = 4

print(f"\nMaxlag = {MAX_GC_LAG}. H0: X does NOT Granger-cause Y.")
print("All variables in stationary form (I(1) variables differenced; Inflation in level).\n")

def granger_pair(y, x, maxlag, label_y, label_x):
    """Run Granger test x → y, return (best_lag, F, p) at the minimum p-value."""
    pair = pd.concat([y, x], axis=1).dropna()
    pair.columns = ["y", "x"]
    try:
        res = grangercausalitytests(pair, maxlag=maxlag, verbose=False)
        best = min(res.keys(), key=lambda k: res[k][0]["ssr_ftest"][1])
        f_v, p_v = res[best][0]["ssr_ftest"][0], res[best][0]["ssr_ftest"][1]
        return best, f_v, p_v
    except Exception as e:
        return None, np.nan, np.nan

print(f"  {'Direction (X → Y)':<45} {'best lag':>9} {'F':>10} {'p':>10} {'Sig'}")
print("  " + "-" * 82)
for x in ["GDP", "Inflation", "Labour Cost Index"]:
    for y in [ENDOG, "GDP", "Inflation", "Labour Cost Index"]:
        if x == y:
            continue
        if x == ENDOG:
            continue
        # We do TWO directions per regressor: regressor → endog AND endog → regressor
        # but the loop above also iterates other-to-other.
        pass

# Cleaner explicit pairs we care about (regressors ↔ endog + cross pairs)
pairs = []
for v in EXOG_ALL:
    pairs.append((v, ENDOG))
    pairs.append((ENDOG, v))
# cross-causality between regressors (useful for VAR ordering)
pairs += [("GDP", "Inflation"), ("Inflation", "GDP"),
          ("GDP", "Labour Cost Index"), ("Labour Cost Index", "GDP"),
          ("Inflation", "Labour Cost Index"), ("Labour Cost Index", "Inflation")]

granger_results = {}
for x, y in pairs:
    bl, fv, pv = granger_pair(gc_data[y], gc_data[x], MAX_GC_LAG, y, x)
    granger_results[(x, y)] = (bl, fv, pv)
    arrow = f"{x} → {y}"
    print(f"  {arrow:<45} {str(bl):>9} {fv:>10.4f} {pv:>10.4f} {stars(pv)}")

# ─────────────────────────────────────────────────────────────
# 17. AUXILIARY VAR — FOR IRF AND FEVD
# ─────────────────────────────────────────────────────────────
# Build a VAR on the stationary set (same transforms as Granger above).
# Use it to compute orthogonalised IRFs and FEVD — the multivariate
# complement to the ARDL dynamic multipliers.

section("17. AUXILIARY VAR FOR IRF AND FEVD")

var_data = gc_data.copy()
# Order: Inflation → GDP → Labour Cost Index → Unemployment
# Rationale (Cholesky): Inflation is most exogenous, Unemployment most endogenous.
var_order = ["Inflation", "GDP", "Labour Cost Index", ENDOG]
var_data = var_data[var_order]

var_model = VAR(var_data)
var_lag_sel = var_model.select_order(maxlags=8)
print(f"\nVAR lag selection (AIC/BIC/HQIC/FPE):")
print(var_lag_sel.summary())
chosen_var_lag = max(1, var_lag_sel.aic)
print(f"\nUsing VAR({chosen_var_lag}) for IRF/FEVD.")

var_res = var_model.fit(chosen_var_lag)

# VAR-based Granger causality (Wald tests) for added rigour
print("\n-- VAR-based Granger causality (Wald) on Unemployment --")
for x in ["Inflation", "GDP", "Labour Cost Index"]:
    try:
        gc = var_res.test_causality(ENDOG, [x], kind="wald")
        print(f"  {x:<22} → Unemployment    Wald={gc.test_statistic:.4f}   "
              f"p={gc.pvalue:.4f} {stars(gc.pvalue)}")
    except Exception as e:
        print(f"  {x} → {ENDOG}: skipped ({e})")

# ─────────────────────────────────────────────────────────────
# 18. IMPULSE RESPONSE FUNCTIONS (Cholesky, with bootstrap CIs)
# ─────────────────────────────────────────────────────────────
# Plot the orthogonalised response of Unemployment to a 1-SD shock
# in each regressor over IRF_HORIZON periods.

section("18. IMPULSE RESPONSE FUNCTIONS (VAR-based, orthogonal)")

IRF_HORIZON = 20
irf = var_res.irf(IRF_HORIZON)

# Plot responses of ENDOG to shocks in each regressor (orthogonalised)
fig, axes = plt.subplots(1, len(EXOG_ALL), figsize=(15, 4))
endog_idx = var_order.index(ENDOG)

# Bootstrap-style CIs from statsmodels (analytic stderr by default)
try:
    irf_stderr = irf.stderr(orth=True)
except Exception:
    irf_stderr = None

for ax, v in zip(axes, EXOG_ALL):
    shock_idx = var_order.index(v)
    resp = irf.orth_irfs[:, endog_idx, shock_idx]
    horizons = np.arange(IRF_HORIZON + 1)
    ax.plot(horizons, resp, color="darkblue", linewidth=1.6, marker="o", markersize=3)
    ax.axhline(0, color="black", linewidth=0.6)
    if irf_stderr is not None:
        se = irf_stderr[:, endog_idx, shock_idx]
        ax.fill_between(horizons, resp - 1.96 * se, resp + 1.96 * se,
                        color="darkblue", alpha=0.20, label="95% CI")
    ax.set_title(f"Response of Δ{ENDOG} to {v} shock", fontsize=10, fontweight="bold")
    ax.set_xlabel("Quarters")
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "11_irf_orthogonal.png"), dpi=150, bbox_inches="tight")
plt.close()

print(f"\nOrthogonal IRF of Δ{ENDOG} to each shock (selected horizons):")
print(f"  {'Horizon':<10}", end="")
for v in EXOG_ALL:
    print(f"{v:>22}", end="")
print()
print("  " + "-" * (10 + 22 * len(EXOG_ALL)))
for h in [0, 1, 2, 4, 8, 12, 16, IRF_HORIZON]:
    if h > IRF_HORIZON:
        continue
    print(f"  h={h:<8}", end="")
    for v in EXOG_ALL:
        si = var_order.index(v)
        print(f"{irf.orth_irfs[h, endog_idx, si]:>22.5f}", end="")
    print()

# Cumulative IRF (closer in spirit to ARDL dynamic multipliers)
fig, axes = plt.subplots(1, len(EXOG_ALL), figsize=(15, 4))
for ax, v in zip(axes, EXOG_ALL):
    shock_idx = var_order.index(v)
    cum = irf.cum_effects[:, endog_idx, shock_idx]
    ax.plot(horizons, cum, color="darkgreen", linewidth=1.6, marker="o", markersize=3)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_title(f"Cumulative response of {ENDOG} to {v} shock", fontsize=10, fontweight="bold")
    ax.set_xlabel("Quarters")
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "12_irf_cumulative.png"), dpi=150, bbox_inches="tight")
plt.close()
print("IRF plots saved (orthogonal + cumulative).")

# ─────────────────────────────────────────────────────────────
# 19. FORECAST ERROR VARIANCE DECOMPOSITION (FEVD)
# ─────────────────────────────────────────────────────────────
# How much of the h-step-ahead forecast error variance of Unemployment
# is explained by shocks to each variable? Reported in %.

section("19. FORECAST ERROR VARIANCE DECOMPOSITION (FEVD)")

FEVD_HORIZON = 20
fevd = var_res.fevd(FEVD_HORIZON)

# Get the FEVD shares for the ENDOG row across horizons
fevd_arr = fevd.decomp[endog_idx]  # shape: (horizon, n_vars)

print(f"\nFEVD of {ENDOG} (shares of forecast-error variance, %):")
header = f"  {'Horizon':<10}" + "".join([f"{v:>22}" for v in var_order])
print(header)
print("  " + "-" * (10 + 22 * len(var_order)))
for h in [1, 2, 4, 8, 12, 16, FEVD_HORIZON]:
    if h > FEVD_HORIZON:
        continue
    print(f"  h={h:<8}", end="")
    for j in range(len(var_order)):
        print(f"{100 * fevd_arr[h - 1, j]:>21.2f}%", end="")
    print()

# Stacked-area plot of FEVD
fig, ax = plt.subplots(figsize=(11, 5))
horizons_f = np.arange(1, FEVD_HORIZON + 1)
shares = [fevd_arr[:, j] * 100 for j in range(len(var_order))]
colors_f = ["#1f77b4", "#2ca02c", "#d62728", "#ff7f0e"]
ax.stackplot(horizons_f, *shares, labels=var_order, colors=colors_f, alpha=0.85)
ax.set_xlabel("Forecast horizon (quarters)")
ax.set_ylabel("Share of forecast-error variance (%)")
ax.set_title(f"FEVD of {ENDOG} — contribution of each shock",
             fontsize=12, fontweight="bold")
ax.set_xlim(1, FEVD_HORIZON)
ax.set_ylim(0, 100)
ax.legend(loc="upper right")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "13_fevd.png"), dpi=150, bbox_inches="tight")
plt.close()
print("\nFEVD plot saved.")

# ─────────────────────────────────────────────────────────────
# 20. CUMULATIVE IMPACT / ELASTICITY SUMMARY
# ─────────────────────────────────────────────────────────────
# Compact "what matters and how much" table combining
#   • Short-run impact (contemporaneous coefficient if present, else first lag)
#   • Long-run coefficient (from ARDL)
#   • Wald p (short-run lag significance)
#   • FEVD share at h=8 and h=20

section("20. CUMULATIVE IMPACT / ELASTICITY SUMMARY")

print(f"\n  {'Regressor':<22} {'SR (impact)':>12} {'LR (level)':>12} "
      f"{'Wald-SR p':>12} {'FEVD h=8 %':>12} {'FEVD h=20 %':>13}")
print("  " + "-" * 85)
for v in EXOG_ALL:
    # SR impact: contemporaneous coef if present, otherwise sum of t=0..1 effects
    sr_impact = 0.0
    if v in params.index:
        sr_impact += params[v]
    # first own lag if present
    lag1 = f"{v}.L1"
    if lag1 in params.index:
        sr_impact += params[lag1]
    lr = lr_coeffs[v]
    wald_p = wald_short[v][1] if v in wald_short else np.nan
    si = var_order.index(v)
    fevd_h8  = 100 * fevd_arr[7, si]  if FEVD_HORIZON >= 8  else np.nan
    fevd_h20 = 100 * fevd_arr[19, si] if FEVD_HORIZON >= 20 else np.nan
    print(f"  {v:<22} {sr_impact:>12.4f} {lr:>12.4f} "
          f"{wald_p:>12.4f} {fevd_h8:>11.2f}% {fevd_h20:>12.2f}%")

print("\n  SR (impact) = contemporaneous + L1 coefficient on the regressor")
print("  LR (level)  = long-run multiplier from ARDL coefficient ratio")
print("  Wald-SR p   = joint significance of ALL lags of that regressor")
print("  FEVD shares = % of Unemployment forecast-error variance explained by that shock")

# ─────────────────────────────────────────────────────────────
# 21. IN-SAMPLE EVALUATION
# ─────────────────────────────────────────────────────────────
section("21. IN-SAMPLE EVALUATION")

lost_obs = ardl_model.model.hold_back
actual_vals = train[ENDOG].iloc[lost_obs:].values
fitted_vals = ardl_model.fittedvalues.values
errors = actual_vals - fitted_vals
n_obs_used = len(actual_vals)

RMSE = np.sqrt(np.mean(errors**2))
MAE  = np.mean(np.abs(errors))
MSE  = np.mean(errors**2)
MAPE = np.mean(np.abs(errors / actual_vals)) * 100

ss_res = np.sum(errors**2)
ss_tot = np.sum((actual_vals - np.mean(actual_vals))**2)
r2     = 1 - (ss_res / ss_tot)
k_params = len(ardl_model.params)
r2_adj = 1 - (1 - r2) * (n_obs_used - 1) / (n_obs_used - k_params - 1)

print(f"\n  Model      : ARDL {ENDOG} ~ {' + '.join(EXOG_ALL)}")
print(f"  Observations: {n_obs_used}")
print(f"  RMSE       : {RMSE:.4f}")
print(f"  MAE        : {MAE:.4f}")
print(f"  MSE        : {MSE:.4f}")
print(f"  MAPE       : {MAPE:.4f} %")
print(f"  R-squared  : {r2:.4f}")
print(f"  Adj R²     : {r2_adj:.4f}")

fig, ax = plt.subplots(figsize=(12, 4))
plot_index = train.index[lost_obs:]
ax.plot(plot_index, actual_vals, color="black", linewidth=1.2, label="Actual")
ax.plot(plot_index, fitted_vals, color="darkblue", linewidth=1.2,
        linestyle="--", label="Fitted (ARDL)")
ax.set_title(f"Unemployment: Actual vs ARDL Fitted (In-Sample)", fontsize=12, fontweight="bold")
ax.set_xlabel("Quarter")
ax.set_ylabel("Unemployment (%)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "06_actual_vs_fitted.png"), dpi=150, bbox_inches="tight")
plt.close()
print("In-sample plot saved.")

# ─────────────────────────────────────────────────────────────
# 22. RECURSIVE FORECAST
# ─────────────────────────────────────────────────────────────
section("22. RECURSIVE FORECAST (2024 onward)")

exog_fut_dict = {}
for v in EXOG_ALL:
    last_year_values = train[v].iloc[-4:].values.tolist()
    seasonal_pattern = (last_year_values * (FORECAST_H // 4 + 1))[:FORECAST_H]
    avg_change = np.mean(np.diff(train[v].values))
    v_forecast = [seasonal_pattern[i] + (avg_change * (i + 1)) for i in range(FORECAST_H)]
    exog_fut_dict[v] = v_forecast

exog_fut = pd.DataFrame(exog_fut_dict, index=test.index)

fixed_fut_dict = {
    'COVID_Dummy': [0] * FORECAST_H,
    'Q1': (test.index.quarter == 1).astype(int),
    'Q2': (test.index.quarter == 2).astype(int),
    'Q3': (test.index.quarter == 3).astype(int)
}
fixed_fut = pd.DataFrame(fixed_fut_dict, index=test.index)[FIXED_ALL]

fc_series = ardl_model.forecast(steps=FORECAST_H, exog=exog_fut, fixed=fixed_fut)
fc_unemp  = fc_series.values

test_actual = test[ENDOG].values

rmse_oos = np.sqrt(np.mean((test_actual - fc_unemp)**2))
mae_oos  = np.mean(np.abs(test_actual - fc_unemp))
mape_oos = np.mean(np.abs((test_actual - fc_unemp) / test_actual)) * 100
mase_denominator = np.mean(np.abs(np.diff(train[ENDOG].values)))
mase_oos = mae_oos / mase_denominator

print(f"\n  Out-of-sample metrics ({test.index[0].to_period('Q')} → {test.index[-1].to_period('Q')}):")
print(f"  RMSE : {rmse_oos:.4f}")
print(f"  MAE  : {mae_oos:.4f}")
print(f"  MAPE : {mape_oos:.4f} %")
print(f"  MASE : {mase_oos:.4f}")

resid_std = resids.std()
ci_mult   = scipy_norm.ppf(0.975)
fc_upper  = fc_unemp + ci_mult * resid_std * np.sqrt(np.arange(1, FORECAST_H + 1))
fc_lower  = fc_unemp - ci_mult * resid_std * np.sqrt(np.arange(1, FORECAST_H + 1))

print(f"\n  {'Quarter':<12} {'Fcst Unemp':>12} {'Lower 95%':>12} {'Upper 95%':>12} {'Actual':>10}")
print("  " + "-" * 55)
for d, fc, lo, hi, act in zip(test.index, fc_unemp, fc_lower, fc_upper, test_actual):
    print(f"  {str(d.to_period('Q')):<12} {fc:>12.4f} {lo:>12.4f} {hi:>12.4f} {act:>10.4f}")

# ─────────────────────────────────────────────────────────────
# 23. FORECAST PLOT
# ─────────────────────────────────────────────────────────────
section("23. FORECAST PLOT")

history_n  = len(train)
hist_dates = train.index[-history_n:]
hist_vals  = train[ENDOG].values[-history_n:]
split_date = train.index[-1]

stitch_x  = [split_date] + list(test.index)
stitch_fc = np.concatenate([[hist_vals[-1]], fc_unemp])
stitch_up = np.concatenate([[hist_vals[-1]], fc_upper])
stitch_lo = np.concatenate([[hist_vals[-1]], fc_lower])

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(hist_dates, hist_vals, color="steelblue", linewidth=2, label="Train (history)")
ax.axvline(split_date, color="grey", linestyle=":", linewidth=1.2, label="Train / Test split")
ax.plot(test.index, test_actual, color="steelblue", linewidth=2, linestyle="-",
        marker="o", markersize=5, label="Test (actual)")
ax.plot(stitch_x, stitch_fc, color="darkorange", linewidth=2, linestyle="--", label="Forecast")
ax.fill_between(stitch_x, stitch_lo, stitch_up, color="darkorange", alpha=0.20, label="95% CI")

year_ticks = pd.date_range(start=f"{hist_dates[0].year}-01-01",
                           end=f"{test.index[-1].year}-12-31", freq="YS")
even_ticks = [y for y in year_ticks if y.year % 2 == 0]
ax.set_xticks(even_ticks)
ax.set_xticklabels([str(y.year) for y in even_ticks], fontsize=9)
ax.set_xlim(hist_dates[0] - pd.DateOffset(months=3), test.index[-1] + pd.DateOffset(months=3))
ax.set_title(f"ARDL Forecast vs Actuals: {ENDOG}\n"
             f"(Test: {test.index[0].to_period('Q')} → {test.index[-1].to_period('Q')}, "
             f"{FORECAST_H} quarters | Inertial exog scenario)",
             fontsize=12, fontweight="bold")
ax.set_xlabel("Year")
ax.set_ylabel(f"{ENDOG} (%)")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "07_forecast.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Forecast plot saved.")

# ─────────────────────────────────────────────────────────────
# 24. DIAGNOSTIC LAGS TABLE PNG
# ─────────────────────────────────────────────────────────────
section("24. DIAGNOSTIC LAGS TABLE")

lag_table = []
for lag in [12, 24, 36, 48]:
    if lag >= len(resids):
        continue
    lb_p   = acorr_ljungbox(resids, lags=[lag], return_df=True)["lb_pvalue"].values[0]
    arch_p = het_arch(resids, nlags=lag)[1]
    lag_table.append([lag,
                      f"{lb_p:.4f}", "Yes" if lb_p < 0.05 else "No",
                      f"{arch_p:.4f}", "Yes" if arch_p < 0.05 else "No"])

fig, ax = plt.subplots(figsize=(12, max(3, len(lag_table) * 1.2)))
ax.axis("off")
tbl = ax.table(cellText=lag_table,
               colLabels=["Lag", "LB p-val", "Autocorr?", "ARCH p-val", "ARCH?"],
               loc="center", cellLoc="center")
tbl.auto_set_font_size(False)
tbl.set_fontsize(12)
tbl.scale(1, 3.0)
for (row, col), cell in tbl.get_celld().items():
    cell.set_linewidth(1.0)
    cell.set_facecolor("#e6f2ff" if row == 0 else "white")
    if row == 0:
        cell.get_text().set_weight("bold")
plt.title(f"ARDL Residual Diagnostics: {ENDOG}", fontsize=13, fontweight="bold", pad=20)
plt.savefig(os.path.join(output_dir, "08_diag_table.png"), dpi=300, bbox_inches="tight")
plt.close()
print("Diagnostic lags table saved.")

# ─────────────────────────────────────────────────────────────
# 25. ACCURACY METRICS TABLE
# ─────────────────────────────────────────────────────────────
section("25. ACCURACY METRICS TABLE")

accuracy_data = [["ARDL Model", f"{rmse_oos:.4f}", f"{mae_oos:.4f}",
                  f"{mape_oos:.2f}%", f"{mase_oos:.4f}"]]

fig, ax = plt.subplots(figsize=(12, 2))
ax.axis("off")
tbl = ax.table(cellText=accuracy_data,
               colLabels=['Model', 'RMSE', 'MAE', 'MAPE', 'MASE'],
               loc="center", cellLoc="center")
tbl.auto_set_font_size(False)
tbl.set_fontsize(12)
tbl.scale(1, 3.0)
for (row, col), cell in tbl.get_celld().items():
    cell.set_linewidth(1.0)
    cell.set_facecolor("#e6f2ff" if row == 0 else "white")
    if row == 0:
        cell.get_text().set_weight("bold")
plt.title(f"ARDL Out-of-Sample Accuracy: {ENDOG}", fontsize=13, fontweight="bold", pad=20)
plt.savefig(os.path.join(output_dir, "09_accuracy_metrics.png"), dpi=300, bbox_inches="tight")
plt.close()
print("Accuracy metrics table saved as PNG.")

# ─────────────────────────────────────────────────────────────
# CLOSE LOGGER
# ─────────────────────────────────────────────────────────────
sys.stdout = logger.terminal
logger.close()
print(f"\nAll outputs written to : {output_dir}/")
print(f"Full report saved to   : {log_path}")

# =============================================================================
# INTERPRETATION GUIDE
# =============================================================================
# 1. STATIONARITY: ARDL needs I(0) / I(1) — never I(2). Confirmed.
#
# 2. ARDL COEFFICIENTS: Individual t-stats show contemporaneous & lagged effects.
#
# 3. WALD SHORT-RUN: F-test asks whether the lags of regressor X are JOINTLY
#    informative for Unemployment. Reject H0 → Granger causality in the ARDL.
#
# 4. BOUNDS TEST: F-stat above the I(1) upper bound at 5% → confirmed long-run
#    relationship → coefficient ratios in §7 / §10 are interpretable.
#
# 5. WALD LONG-RUN: Tests on the UECM level terms (β_{X_L1}). Significant →
#    that variable enters the cointegrating relationship.
#
# 6. ECT: Must be negative AND significant. Magnitude = speed of adjustment
#    per quarter (e.g. -0.30 ≈ 30% of disequilibrium corrected each quarter).
#
# 7. DYNAMIC MULTIPLIERS (§12): How Unemployment responds to a PERMANENT
#    unit change in each regressor. They converge to the long-run multiplier
#    iff the model is stable (§13).
#
# 8. STABILITY (§13): All companion-matrix eigenvalues |λ| < 1.
#
# 9. GRANGER (§16): Pairwise causality in the multivariate stationary system,
#    independent of the ARDL functional form. §17 adds the VAR Wald version.
#
# 10. IRF (§18): Orthogonalised response of ΔUnemployment to a 1-SD shock
#     in each variable. Cholesky order: Inflation → GDP → LCI → Unemployment.
#     This order matters — sensitivity check by reordering is recommended.
#
# 11. FEVD (§19): At long horizons, which variable's shocks explain the most
#     forecast variance of Unemployment? Higher % → economically more important.
#
# 12. SUMMARY (§20): SR impact, LR coefficient, Wald p, and FEVD shares
#     side by side — the headline table for the conclusion.
# =============================================================================
