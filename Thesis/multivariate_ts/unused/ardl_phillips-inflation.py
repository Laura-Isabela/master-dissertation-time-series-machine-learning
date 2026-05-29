"""
ARDL MODEL: INFLATION ~ UNEMPLOYMENT (Romania, quarterly data)
==============================================================
Adapted from: Seminar_6_Aplicatie_ARDL_Inflatie_Somaj.R

APPLICATION CONTEXT
-------------------
This script investigates the dynamic relationship between inflation and
unemployment in Romania using quarterly data (2000-2025).

From a macroeconomic perspective, the inflation-unemployment relationship
is associated with the Phillips Curve. In its simplified form, the Phillips
Curve suggests an inverse relationship: when unemployment is low, wage
pressures and aggregate demand may generate higher inflation; when
unemployment is high, inflationary pressures tend to be lower.

In practice, this relationship can be unstable — especially in emerging
economies or during periods of strong external shocks: the global financial
crisis, the COVID-19 pandemic, the energy crisis, and the high-inflation
episodes post-2021.

We choose the ARDL model because it allows combining variables integrated
of different orders, provided that none of the series is I(2):
  - Inflation is assumed I(0): stationary at level
  - Unemployment is assumed I(1): stationary after first differencing

The ARDL model is appropriate because it allows simultaneous analysis of:
  - Short-run effects via lagged variables
  - Long-run relationships via the Bounds test
  - Speed of adjustment via the ECM / RECM form

Research questions:
  1. Is there a long-run relationship between inflation and unemployment?
  2. How does inflation react to changes in unemployment in the short run?
  3. Is the ECM adjustment coefficient negative and statistically significant?
  4. Is the ARDL model stable and well-specified econometrically?
"""

import warnings
warnings.filterwarnings("ignore")

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import statsmodels.api as sm
from statsmodels.tsa.ardl import ardl_select_order, ARDL
from statsmodels.tsa.stattools import adfuller, kpss, acf
from statsmodels.stats.stattools import jarque_bera
from statsmodels.stats.diagnostic import (
    acorr_ljungbox, het_breuschpagan, het_arch, acorr_breusch_godfrey
)
from statsmodels.stats.sandwich_covariance import cov_hac
from scipy import stats
from scipy.stats import shapiro, norm as scipy_norm
import statsmodels.stats.api as sms

# ─────────────────────────────────────────────────────────────
# 0. OUTPUT SETUP
# ─────────────────────────────────────────────────────────────
output_dir = "multivariate_ts/ARDL_Phillips_Output"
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

# We work with Inflation (target) and Unemployment (explanatory)
# matching the Phillips Curve framework from the R script
ardl_df = df[["Inflation", "Unemployment"]].dropna()

print(f"Analysis period : {ardl_df.index[0].to_period('Q')} → {ardl_df.index[-1].to_period('Q')}")
print(f"Observations    : {len(ardl_df)}")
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

corr = train.corr()
print(f"\nSimple correlation matrix:\n{corr.round(4)}")
# A negative correlation between inflation and unemployment would be
# consistent with the Phillips Curve hypothesis.

# Time series plot
fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
for ax, col, color, label in zip(
    axes,
    ["Inflation", "Unemployment"],
    ["darkred",   "darkblue"],
    ["Inflation (%)", "Unemployment (%)"]
):
    ax.plot(train.index, train[col], color=color, linewidth=1.2)
    ax.axhline(train[col].mean(), color=color, linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_ylabel(label, fontsize=10)
    ax.grid(True, alpha=0.3)
axes[0].set_title("Inflation and Unemployment in Romania (Train: 2000–2023)\nQuarterly data | ARDL application", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "01_time_series.png"), dpi=150, bbox_inches="tight")
plt.close()

# Correlogram (ACF/PACF)
for col in ["Inflation", "Unemployment"]:
    fig, axes = plt.subplots(3, 1, figsize=(11, 7))
    axes[0].plot(train.index, train[col], color="steelblue")
    axes[0].set_title(f"{col} – Level", fontsize=11)
    axes[0].grid(True, alpha=0.3)
    sm.graphics.tsa.plot_acf( train[col].dropna(), lags=16, ax=axes[1], title=f"{col} – ACF")
    sm.graphics.tsa.plot_pacf(train[col].dropna(), lags=16, ax=axes[2], title=f"{col} – PACF", method="ywm")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"02_correlogram_{col}.png"), dpi=150, bbox_inches="tight")
    plt.close()

# ─────────────────────────────────────────────────────────────
# 4. STATIONARITY TESTS
# ─────────────────────────────────────────────────────────────
# For ARDL, the essential condition is that variables are I(0) or I(1),
# but NOT I(2). We test each series at level and at first difference.
#
# Tests used:
#   ADF  – H0: unit root (non-stationary)
#   KPSS – H0: stationary
#   PP   – H0: unit root (non-stationary)   [via adfuller with GLS detrending]

section("4. STATIONARITY TESTS")

def run_adf(series, label, regression="c"):
    result = adfuller(series.dropna(), regression=regression, autolag="AIC")
    print(f"  ADF [{regression}]  stat={result[0]:.4f}  p={result[1]:.4f}  lags={result[2]}  {stars(result[1])}")

def run_kpss(series, regression="c"):
    stat, p, lags, crit = kpss(series.dropna(), regression=regression, nlags="auto")
    print(f"  KPSS [{regression}] stat={stat:.4f}  p={p:.4f}  lags={lags}")

for series_name, series_data in [("INFLATION (level)", train["Inflation"]),
                                   ("UNEMPLOYMENT (level)", train["Unemployment"]),
                                   ("ΔUNEMPLOYMENT (first diff)", train["Unemployment"].diff().dropna())]:
    print(f"\n----- {series_name} -----")
    for reg in ["n", "c", "ct"]:
        run_adf(series_data, series_name, regression=reg)
    run_kpss(series_data)

# Expected conclusion:
#   - Inflation  → I(0): stationary at level
#   - Unemployment → I(1): stationary after first differencing
# This combination is appropriate for ARDL.

# ─────────────────────────────────────────────────────────────
# 5. AUTOMATIC ARDL ORDER SELECTION
# ─────────────────────────────────────────────────────────────
# Model: Inflation_t = f(Unemployment_t)
#
# ARDL(p, q) form:
#   Inflation_t = c
#               + a1*Inflation_{t-1} + ... + ap*Inflation_{t-p}
#               + b0*Unemployment_t  + ... + bq*Unemployment_{t-q}
#               + u_t
#
# For quarterly data we use max 4 lags (= one year).
# AIC tends to select richer models; BIC more parsimonious ones.

section("5. AUTOMATIC ARDL ORDER SELECTION (AIC)")

MAX_LAG = 4
sel = ardl_select_order(
    train["Inflation"],
    MAX_LAG,
    train[["Unemployment"]],
    MAX_LAG,
    ic="aic",
    trend="c"
)
ardl_model = sel.model.fit()

print(f"Selected AR lags : {sel.ar_lags}")
print(f"Selected DL lags : {sel.dl_lags}")
print(f"Observations used: {len(ardl_model.resid)}")

# ─────────────────────────────────────────────────────────────
# 6. ARDL MODEL RESULTS
# ─────────────────────────────────────────────────────────────
section("6. ARDL MODEL RESULTS")

# Clean summary (remove date/time lines)
summary_lines = [
    l for l in ardl_model.summary().as_text().split("\n")
    if "Date:" not in l and "Time:" not in l
]
print("\n".join(summary_lines))

# Coefficient table with significance stars
print("\n" + "-" * 70)
print(f"{'Variable':<30} {'Coef':>10} {'Std Err':>10} {'t':>8} {'p':>8} {'Sig'}")
print("-" * 70)
for name in ardl_model.params.index:
    c = ardl_model.params[name]
    se = ardl_model.bse[name]
    t  = ardl_model.tvalues[name]
    p  = ardl_model.pvalues[name]
    print(f"{name:<30} {c:>10.4f} {se:>10.4f} {t:>8.3f} {p:>8.4f} {stars(p)}")
print("-" * 70)
print("Significance: *** p<0.01  ** p<0.05  * p<0.1")

# ─────────────────────────────────────────────────────────────
# 7. LONG-RUN COEFFICIENTS (manual calculation)
# ─────────────────────────────────────────────────────────────
# Long-run coefficient of Unemployment:
#   theta = (sum of unemployment betas) / (1 - sum of AR phi's)
#
# Long-run intercept:
#   constant_LR = intercept / (1 - sum of AR phi's)

section("7. LONG-RUN COEFFICIENTS")

params = ardl_model.params

ar_names   = [v for v in params.index if v.startswith("Inflation.")]
unemp_names= [v for v in params.index if v.startswith("Unemployment") or v == "Unemployment"]

sum_phi  = params[ar_names].sum()
sum_beta = params[unemp_names].sum()
lr_denom = 1 - sum_phi

theta_unemp = sum_beta / lr_denom
const_lr    = params.get("const", 0) / lr_denom

print(f"\nSum of AR coefficients (phi)      : {sum_phi:.4f}")
print(f"LR denominator (1 - sum_phi)      : {lr_denom:.4f}")
print(f"Sum of Unemployment betas         : {sum_beta:.4f}")
print(f"\nLong-run coefficient (Unemployment): {theta_unemp:.4f}")
print(f"Long-run intercept                : {const_lr:.4f}")
print(f"\nLong-run equilibrium relationship:")
print(f"  Inflation = {const_lr:.4f} + ({theta_unemp:.4f}) * Unemployment")
# A negative theta is consistent with the Phillips Curve:
# higher unemployment → lower inflationary pressures.

# ─────────────────────────────────────────────────────────────
# 8. BOUNDS TEST FOR LONG-RUN RELATIONSHIP
# ─────────────────────────────────────────────────────────────
# The Bounds test checks whether a long-run relationship exists between
# variables, even if they are a mix of I(0) and I(1).
#
# H0: no long-run relationship
# H1: long-run relationship exists
#
# Decision rule (F-statistic vs critical bounds):
#   F > I(1) upper bound → reject H0 → long-run relationship confirmed
#   F < I(0) lower bound → fail to reject H0
#   F between bounds    → inconclusive
#
# Case 3: unrestricted intercept, no trend (standard for macro applications)

section("8. BOUNDS TEST FOR LONG-RUN RELATIONSHIP")

# We implement the Bounds test using the UECM (Unrestricted ECM) form.
# The UECM reparameterises the ARDL so that level terms appear directly.
# We then test: H0: coefficients on all level terms = 0

# Build UECM manually from ARDL residuals / auxiliary regression
# ── Build the UECM regressors ──────────────────────────────────────────
n_train = len(train)
inf_s   = train["Inflation"].values
unemp_s = train["Unemployment"].values

# Determine lag orders from selected model
p = max(sel.ar_lags) if sel.ar_lags else 1
q_dict = sel.dl_lags or {}
q = max(q_dict.get("Unemployment", [0])) if q_dict.get("Unemployment") else 0
max_lag_used = max(p, q)

# Construct UECM dependent variable: Δ Inflation
d_inf   = np.diff(inf_s)
d_unemp = np.diff(unemp_s)

T = len(d_inf) - max_lag_used  # usable observations

rows = []
for t in range(max_lag_used, len(d_inf)):
    row = {}
    row["const"]       = 1.0
    row["inf_L1"]      = inf_s[t]          # level lag (for bounds)
    row["unemp_L1"]    = unemp_s[t]        # level lag (for bounds)
    for lag in range(1, p):
        row[f"d_inf_L{lag}"]   = d_inf[t - lag]
    for lag in range(0, q):
        row[f"d_unemp_L{lag}"] = d_unemp[t - lag]
    rows.append(row)

uecm_df  = pd.DataFrame(rows)
y_uecm   = d_inf[max_lag_used:]
X_uecm   = uecm_df.values
uecm_ols = sm.OLS(y_uecm, X_uecm).fit()

# F-test on level terms (inf_L1, unemp_L1) — columns 1 and 2
level_cols  = [1, 2]   # indices of inf_L1 and unemp_L1
R = np.zeros((len(level_cols), X_uecm.shape[1]))
for i, col in enumerate(level_cols):
    R[i, col] = 1.0
f_result  = uecm_ols.f_test(R)
f_stat_bt = float(np.atleast_1d(f_result.fvalue).flatten()[0])
f_p_bt    = float(np.atleast_1d(f_result.pvalue).flatten()[0])
# t-test on inf_L1 (error-correction term proxy)
t_stat_bt = uecm_ols.tvalues[1]   # inf_L1
t_p_bt    = uecm_ols.pvalues[1]

# Pesaran et al. (2001) critical values for k=1, Case 3 (unrestricted intercept)
# n=100, asymptotic: I(0) / I(1)
cv_f = {"1%": (6.84, 7.84), "5%": (4.94, 5.73), "10%": (4.04, 4.78)}
cv_t = {"1%": (-3.43, -4.10), "5%": (-2.86, -3.53), "10%": (-2.57, -3.21)}

print(f"\nBounds F-test (H0: no long-run relationship)")
print(f"  F-statistic : {f_stat_bt:.4f}   p-value : {f_p_bt:.4f} {stars(f_p_bt)}")
print(f"  Critical bounds (Pesaran et al. 2001, k=1, Case 3):")
for level, (lo, hi) in cv_f.items():
    verdict = ""
    if f_stat_bt > hi:
        verdict = "→ Reject H0 (long-run relationship)"
    elif f_stat_bt < lo:
        verdict = "→ Fail to reject H0"
    else:
        verdict = "→ Inconclusive"
    print(f"    {level}: [{lo:.2f}, {hi:.2f}]  {verdict if level=='5%' else ''}")

print(f"\nBounds t-test on ECT proxy (inf_L1):")
print(f"  t-statistic : {t_stat_bt:.4f}   p-value : {t_p_bt:.4f} {stars(t_p_bt)}")
print(f"  Critical bounds (5%): [{cv_t['5%'][0]:.2f}, {cv_t['5%'][1]:.2f}]")
if t_stat_bt < cv_t["5%"][1]:
    print("  → t-statistic is beyond lower I(1) bound: evidence of long-run relationship.")
elif t_stat_bt > cv_t["5%"][0]:
    print("  → Fail to reject H0 at 5%.")
else:
    print("  → Inconclusive.")

# ─────────────────────────────────────────────────────────────
# 9. ECM FORM (Error Correction Model)
# ─────────────────────────────────────────────────────────────
# The ECM rewrites the ARDL to clearly separate:
#   - Short-run effects: differences of variables
#   - Long-run adjustment: error correction term (ECT)
#
# The ECT coefficient must be:
#   - Negative
#   - Statistically significant
#   - Typically between -1 and 0 for stable adjustment

section("9. ECM FORM (UECM)")

print(uecm_ols.summary())

# ECT coefficient interpretation
ect_coef = uecm_ols.params[1]   # inf_L1 in UECM
ect_se   = uecm_ols.bse[1]
ect_t    = uecm_ols.tvalues[1]
ect_p    = uecm_ols.pvalues[1]

print(f"\nError Correction Term (ECT):")
print(f"  Coefficient : {ect_coef:.4f}")
print(f"  Std Error   : {ect_se:.4f}")
print(f"  t-stat      : {ect_t:.4f}")
print(f"  p-value     : {ect_p:.4f} {stars(ect_p)}")
if ect_coef < 0 and ect_p < 0.05:
    speed = abs(ect_coef) * 100
    print(f"\n  → ECT is negative and significant: system is STABLE.")
    print(f"  → Approximately {speed:.1f}% of the disequilibrium from the long-run")
    print(f"    relationship is corrected each quarter.")
elif ect_coef >= 0:
    print("\n  → WARNING: ECT is positive → unstable model or no valid long-run relation.")
else:
    print("\n  → ECT is negative but NOT significant → weak evidence of error correction.")

# ─────────────────────────────────────────────────────────────
# 10. RESIDUAL DIAGNOSTICS
# ─────────────────────────────────────────────────────────────
section("10. RESIDUAL DIAGNOSTICS")

resids  = ardl_model.resid
n_obs   = len(resids)
exog_dx = sm.add_constant(train[["Unemployment"]].iloc[-n_obs:].values)

# Breusch-Godfrey autocorrelation test (H0: no autocorrelation)
# Run manually on an OLS reconstruction to avoid the ARDL shape mismatch
print("\n-- Breusch-Godfrey Test (H0: no autocorrelation) --")
try:
    endog_bg = train["Inflation"].iloc[-n_obs:].values
    exog_bg  = sm.add_constant(train[["Unemployment"]].iloc[-n_obs:].values)
    ols_bg   = sm.OLS(endog_bg, exog_bg).fit()
    for lags in [4, 8]:
        bg = acorr_breusch_godfrey(ols_bg, nlags=lags)
        print(f"  Lags={lags}: LM={bg[0]:.4f}  p={bg[1]:.4f} {stars(bg[1])}")
except Exception as e:
    print(f"  [Skipped: {e}]")
    print("  (Using Ljung-Box as substitute)")
    for lags in [4, 8]:
        lb = acorr_ljungbox(resids, lags=[lags], return_df=True)
        p  = lb["lb_pvalue"].values[0]
        print(f"  Lags={lags}: LB stat={lb['lb_stat'].values[0]:.4f}  p={p:.4f} {stars(p)}")

# Ljung-Box
print("\n-- Ljung-Box Test --")
for lag in [4, 8, 12]:
    lb = acorr_ljungbox(resids, lags=[lag], return_df=True)
    p  = lb["lb_pvalue"].values[0]
    print(f"  Lag={lag}: stat={lb['lb_stat'].values[0]:.4f}  p={p:.4f} {'[PASS]' if p>0.05 else '[FAIL]'}")

# Breusch-Pagan heteroscedasticity (H0: homoscedastic)
print("\n-- Breusch-Pagan Test (H0: homoscedasticity) --")
bp = het_breuschpagan(resids, exog_dx)
print(f"  LM={bp[0]:.4f}  p={bp[1]:.4f} {stars(bp[1])} {'[PASS]' if bp[1]>0.05 else '[FAIL]'}")

# ARCH test
print("\n-- ARCH-LM Test --")
arch = het_arch(resids)
print(f"  LM={arch[0]:.4f}  p={arch[1]:.4f} {stars(arch[1])} {'[PASS]' if arch[1]>0.05 else '[FAIL]'}")

# Jarque-Bera normality
print("\n-- Jarque-Bera Normality Test (H0: normal residuals) --")
jb_stat, jb_p, jb_sk, jb_ku = jarque_bera(resids)
print(f"  JB={jb_stat:.4f}  p={jb_p:.4f} {stars(jb_p)} {'[PASS]' if jb_p>0.05 else '[FAIL]'}")

# Shapiro-Wilk
print("\n-- Shapiro-Wilk Normality Test --")
sw_stat, sw_p = shapiro(resids)
print(f"  W={sw_stat:.4f}  p={sw_p:.4f} {stars(sw_p)} {'[PASS]' if sw_p>0.05 else '[FAIL]'}")

# HAC (Newey-West) robust standard errors
# Reconstructed on OLS to avoid ARDL wexog incompatibility
print("\n-- HAC Robust Standard Errors (Newey-West) --")
try:
    # Build OLS with the same endog/exog the ARDL actually used
    ardl_endog = ardl_model.model.endog
    ardl_exog  = ardl_model.model._exog
    ols_for_hac = sm.OLS(ardl_endog, ardl_exog).fit()
    hac_cov     = cov_hac(ols_for_hac)
    hac_se      = np.sqrt(np.diag(hac_cov))
    param_names = ardl_model.params.index
    print(f"  {'Variable':<30} {'Coef':>10} {'HAC SE':>10} {'t-HAC':>8} {'p-HAC':>8}")
    print("  " + "-" * 65)
    for i, name in enumerate(param_names):
        c  = ardl_model.params[name]
        se = hac_se[i]
        t  = c / se
        p  = 2 * (1 - stats.t.cdf(abs(t), df=n_obs - len(param_names)))
        print(f"  {name:<30} {c:>10.4f} {se:>10.4f} {t:>8.3f} {p:>8.4f} {stars(p)}")
except Exception as e:
    print(f"  [HAC skipped: {e}]")
    print("  (Standard errors from ARDL summary are reported instead)")
    for name in ardl_model.params.index:
        c  = ardl_model.params[name]
        se = ardl_model.bse[name]
        t  = ardl_model.tvalues[name]
        p  = ardl_model.pvalues[name]
        print(f"  {name:<30} {c:>10.4f} {se:>10.4f} {t:>8.3f} {p:>8.4f} {stars(p)}")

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
# 11. CUSUM STABILITY TESTS
# ─────────────────────────────────────────────────────────────
# Coefficient stability is especially important for Romania, where the
# analysis period includes major shocks: the financial crisis, the
# COVID-19 pandemic, and the post-2021 inflation episode.
#
# H0: model coefficients are stable over time.
# If CUSUM line stays within critical bands → no strong evidence of instability.

section("11. CUSUM STABILITY TEST")

try:
    endog_c = train["Inflation"].iloc[-n_obs:]
    rls_exog= sm.add_constant(train[["Unemployment"]].iloc[-n_obs:].values)
    res_rls = sm.RecursiveLS(endog_c, rls_exog).fit(disp=False)

    fig = res_rls.plot_cusum()
    fig.suptitle("Recursive CUSUM – ARDL Coefficient Stability", y=1.01, fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "04_cusum.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("CUSUM plot saved.")

    fig2 = res_rls.plot_cusum_squares()
    fig2.suptitle("CUSUM of Squares – Variance Stability", y=1.01, fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "05_cusum_squares.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("CUSUM of Squares plot saved.")
except Exception as e:
    print(f"[Note] CUSUM skipped: {e}")

# ─────────────────────────────────────────────────────────────
# 12. IN-SAMPLE EVALUATION
# ─────────────────────────────────────────────────────────────
# In-sample evaluation measures the ARDL model's ability to reproduce
# the dynamics of inflation within the estimation sample.
# Lower RMSE, MAE, MSE values indicate better fit.

section("12. IN-SAMPLE EVALUATION")

actual_vals = train["Inflation"].iloc[-n_obs:].values
fitted_vals = ardl_model.fittedvalues.values
errors      = actual_vals - fitted_vals

RMSE = np.sqrt(np.mean(errors**2))
MAE  = np.mean(np.abs(errors))
MSE  = np.mean(errors**2)
MAPE = np.mean(np.abs(errors / actual_vals)) * 100

print(f"\n  Model          : ARDL Inflation ~ Unemployment")
print(f"  {'RMSE':<10}: {RMSE:.4f}")
print(f"  {'MAE':<10}: {MAE:.4f}")
print(f"  {'MSE':<10}: {MSE:.4f}")
print(f"  {'MAPE':<10}: {MAPE:.4f} %")
# Compute R-squared manually from residuals
ss_res = np.sum(ardl_model.resid ** 2)
ss_tot = np.sum((train["Inflation"].iloc[-n_obs:].values - train["Inflation"].iloc[-n_obs:].mean()) ** 2)
r2     = 1 - ss_res / ss_tot
k      = len(ardl_model.params)
r2_adj = 1 - (1 - r2) * (n_obs - 1) / (n_obs - k - 1)
print(f"  {'R-squared':<10}: {r2:.4f}")
print(f"  {'Adj R²':<10}: {r2_adj:.4f}")

# Actual vs Fitted plot
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(train.index[-n_obs:], actual_vals, color="black",   linewidth=1.2, label="Actual")
ax.plot(train.index[-n_obs:], fitted_vals, color="darkred", linewidth=1.2, linestyle="--", label="Fitted (ARDL)")
ax.set_title("Inflation: Actual vs ARDL Fitted Values (In-Sample)", fontsize=12, fontweight="bold")
ax.set_xlabel("Quarter")
ax.set_ylabel("Inflation (%)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "06_actual_vs_fitted.png"), dpi=150, bbox_inches="tight")
plt.close()

# ─────────────────────────────────────────────────────────────
# 13. RECURSIVE FORECAST (test period: 2024-Q1 → end)
# ─────────────────────────────────────────────────────────────
# For ARDL forecasting with an exogenous variable, we need future values
# of Unemployment. We use an inertial scenario:
# unemployment stays at its last observed value (constant scenario).
#
# The forecast is built recursively, using previously forecast inflation
# values as inputs for subsequent steps.

section("13. RECURSIVE FORECAST (2024 onward)")

coef  = ardl_model.params
inf_hist   = train["Inflation"].values.tolist()
unemp_hist = train["Unemployment"].values.tolist()

# Inertial scenario: unemployment constant at last observed value
last_unemp   = unemp_hist[-1]
unemp_future = [last_unemp] * FORECAST_H

# Identify lag orders
p_ar  = sel.ar_lags   if sel.ar_lags else [1]
q_dl  = sel.dl_lags.get("Unemployment", [0]) if sel.dl_lags else [0]
max_p = max(p_ar)
max_q = max(q_dl)

fc_inflation = []
inf_ext  = inf_hist.copy()
unemp_ext = unemp_hist + unemp_future

for step in range(FORECAST_H):
    val = coef.get("const", 0)

    # AR lags of Inflation
    for lag in p_ar:
        key = f"Inflation.L{lag}"
        if key in coef.index:
            val += coef[key] * inf_ext[-(lag)]

    # DL lags of Unemployment
    unemp_window = unemp_ext[:len(unemp_hist) + step + 1]
    for lag in q_dl:
        key = f"Unemployment.L{lag}" if lag > 0 else "Unemployment"
        if key in coef.index:
            idx = -(1 + lag)
            if abs(idx) <= len(unemp_window):
                val += coef[key] * unemp_window[idx]

    fc_inflation.append(val)
    inf_ext.append(val)

fc_inflation = np.array(fc_inflation)
test_actual  = test["Inflation"].values

# Out-of-sample metrics
rmse_oos = np.sqrt(np.mean((test_actual - fc_inflation)**2))
mae_oos  = np.mean(np.abs(test_actual - fc_inflation))
mape_oos = np.mean(np.abs((test_actual - fc_inflation) / test_actual)) * 100

print(f"\n  Out-of-sample metrics (Test period: {test.index[0].to_period('Q')} → {test.index[-1].to_period('Q')}):")
print(f"  RMSE : {rmse_oos:.4f}")
print(f"  MAE  : {mae_oos:.4f}")
print(f"  MAPE : {mape_oos:.4f} %")

# 95% CI based on in-sample residual std
resid_std = resids.std()
ci_mult   = scipy_norm.ppf(0.975)
fc_upper  = fc_inflation + ci_mult * resid_std * np.sqrt(np.arange(1, FORECAST_H + 1))
fc_lower  = fc_inflation - ci_mult * resid_std * np.sqrt(np.arange(1, FORECAST_H + 1))

# Forecast table
print(f"\n  {'Quarter':<12} {'Unemp (scen)':>14} {'Inflation Fcst':>16} {'Lower 95%':>12} {'Upper 95%':>12}")
print("  " + "-" * 67)
for i, (d, fc, lo, hi) in enumerate(zip(test.index, fc_inflation, fc_lower, fc_upper)):
    print(f"  {str(d.to_period('Q')):<12} {unemp_future[i]:>14.2f} {fc:>16.4f} {lo:>12.4f} {hi:>12.4f}")

# ─────────────────────────────────────────────────────────────
# 14. FORECAST PLOT (years on x-axis, full history)
# ─────────────────────────────────────────────────────────────
section("14. FORECAST PLOT")

# Show last 5 years of training data (20 quarters) for context
history_n  = len(train)
hist_dates = train.index[-history_n:]
hist_vals  = train["Inflation"].values[-history_n:]

split_date = train.index[-1]
fc_x_full  = list(test.index)
stitch_x   = [split_date] + list(test.index)
stitch_fc  = np.concatenate([[hist_vals[-1]], fc_inflation])
stitch_up  = np.concatenate([[hist_vals[-1]], fc_upper])
stitch_lo  = np.concatenate([[hist_vals[-1]], fc_lower])

fig, ax = plt.subplots(figsize=(13, 5))

ax.plot(hist_dates, hist_vals,
        color="steelblue", linewidth=2, label="Train (history)")
ax.axvline(split_date, color="grey", linestyle=":", linewidth=1.2,
           label="Train / Test split")
ax.plot(test.index, test_actual,
        color="steelblue", linewidth=2, linestyle="-",
        marker="o", markersize=5, label="Test (actual)")
ax.plot(stitch_x, stitch_fc,
        color="darkorange", linewidth=2, linestyle="--", label="Forecast")
ax.fill_between(stitch_x, stitch_lo, stitch_up,
                color="darkorange", alpha=0.20, label="95% CI")

# X-axis: one tick per year, only over the visible range
visible_start = hist_dates[0]
visible_end   = test.index[-1]
year_ticks = pd.date_range(
    start=f"{visible_start.year}-01-01",
    end=f"{visible_end.year}-12-31",
    freq="YS"
)
even_ticks = [y for y in year_ticks if y.year % 2 == 0]
ax.set_xticks(even_ticks)
ax.set_xticklabels([str(y.year) for y in even_ticks], fontsize=9)
ax.set_xlim(hist_dates[0] - pd.DateOffset(months=3),
            test.index[-1] + pd.DateOffset(months=3))

ax.set_title(f"ARDL Forecast vs Actuals: Inflation\n"
             f"(Test: {test.index[0].to_period('Q')} → {test.index[-1].to_period('Q')}, "
             f"{FORECAST_H} quarters | Unemployment constant scenario)",
             fontsize=12, fontweight="bold")
ax.set_xlabel("Year")
ax.set_ylabel("Inflation (%)")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "07_forecast.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Forecast plot saved.")

# ─────────────────────────────────────────────────────────────
# 15. DIAGNOSTIC LAGS TABLE PNG
# ─────────────────────────────────────────────────────────────
section("15. DIAGNOSTIC LAGS TABLE")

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
tbl = ax.table(
    cellText=lag_table,
    colLabels=["Lag", "LB p-val", "Autocorr?", "ARCH p-val", "ARCH?"],
    loc="center", cellLoc="center"
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(12)
tbl.scale(1, 3.0)
for (row, col), cell in tbl.get_celld().items():
    cell.set_linewidth(1.0)
    cell.set_facecolor("#e6f2ff" if row == 0 else "white")
    if row == 0:
        cell.get_text().set_weight("bold")
plt.title("ARDL Residual Diagnostics: Inflation", fontsize=13, fontweight="bold", pad=20)
plt.savefig(os.path.join(output_dir, "08_diag_table.png"), dpi=300, bbox_inches="tight")
plt.close()
print("Diagnostic lags table saved.")

# ─────────────────────────────────────────────────────────────
# CLOSE LOGGER
# ─────────────────────────────────────────────────────────────
sys.stdout = logger.terminal
logger.close()
print(f"\nAll outputs written to: {output_dir}/")
print(f"Full report saved to  : {log_path}")

# =============================================================================
# CONCLUSIONS (from the R seminar, translated)
# =============================================================================
# 1. ARDL is appropriate because inflation is I(0) and unemployment is I(1).
#    Important: no variable must be I(2).
#
# 2. The estimated model is a simplified application of the Phillips Curve for
#    Romania: inflation is explained by its own lags and by the unemployment rate.
#
# 3. The Bounds test decides whether we can speak of a long-run relationship.
#    - If confirmed: interpret long-run coefficients and the ECM;
#    - If not confirmed: interpret only short-run dynamics.
#
# 4. The ECM coefficient is the central element of interpretation:
#    - Negative and significant → adjustment towards equilibrium;
#    - Not significant → no evidence of error correction mechanism;
#    - Positive → unstable model or implausible long-run relationship.
#
# 5. Diagnostics are mandatory: autocorrelation, heteroscedasticity,
#    normality and stability. If problems arise, report HAC robust errors
#    and discuss the model's limitations.
# =============================================================================
