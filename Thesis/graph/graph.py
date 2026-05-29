import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── canvas ────────────────────────────────────────────────────────────────────
FIG_W, FIG_H = 18, 26.1
fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
ax.set_xlim(0, FIG_W)
ax.set_ylim(0, FIG_H)
ax.axis("off")
fig.patch.set_facecolor("#FFFFFF")

# ── palette ───────────────────────────────────────────────────────────────────
GRAY   = dict(fc="#E8E6DE", ec="#8C8A82", tc="#3d3d3a")
BLUE   = dict(fc="#B8D4EF", ec="#32638F", tc="#112438")
TEAL   = dict(fc="#9FE1CB", ec="#0F6E56", tc="#04342C")
PURPLE = dict(fc="#CECBF6", ec="#534AB7", tc="#26215C")
BLUE_HDR = dict(fc="#7AB0E0", ec="#1E4466", tc="#081524")
TEAL_HDR   = dict(fc="#68C2A7", ec="#116D54", tc="#04382F")

# ── helpers ───────────────────────────────────────────────────────────────────
def box(ax, x, y, w, h, label, subs=None, style=GRAY, fontsize=20, subfontsize=14):
    """
    subs: list of strings rendered as smaller subtitle lines below the main label.
    """
    rx, ry = x - w/2, y - h/2
    patch = mpatches.FancyBboxPatch(
        (rx, ry), w, h,
        boxstyle="round,pad=0.04",
        facecolor=style["fc"], edgecolor=style["ec"], linewidth=0.8, zorder=3
    )
    ax.add_patch(patch)
    if subs:
        if len(subs) == 1:
            ax.text(x, y + 0.15, label, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=style["tc"], zorder=4)
            ax.text(x, y - 0.20, subs[0], ha="center", va="center", fontsize=subfontsize, color=style["tc"], zorder=4)
        elif len(subs) == 2:
            ax.text(x, y + 0.22, label, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=style["tc"], zorder=4)
            ax.text(x, y - 0.08, subs[0], ha="center", va="center", fontsize=subfontsize, color=style["tc"], zorder=4)
            ax.text(x, y - 0.28, subs[1], ha="center", va="center", fontsize=subfontsize, color=style["tc"], zorder=4)
        else:
            ax.text(x, y + 0.28, label, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=style["tc"], zorder=4)
            ax.text(x, y - 0.02, subs[0], ha="center", va="center", fontsize=subfontsize, color=style["tc"], zorder=4)
            ax.text(x, y - 0.22, subs[1], ha="center", va="center", fontsize=subfontsize, color=style["tc"], zorder=4)
            ax.text(x, y - 0.42, subs[2], ha="center", va="center", fontsize=subfontsize, color=style["tc"], zorder=4)
    else:
        ax.text(x, y, label, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=style["tc"], zorder=4)

def arrow(ax, x1, y1, x2, y2, color="#888780"):
    # Connect coordinates precisely without floating gaps
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color,
                                lw=0.9, mutation_scale=10), zorder=2)

def hline(ax, x1, x2, y, color="#AAAAAA"):
    ax.plot([x1, x2], [y, y], color=color, lw=0.8, zorder=1)

def vline(ax, x, y1, y2, color="#AAAAAA"):
    ax.plot([x, x], [y1, y2], color=color, lw=0.8, zorder=1)

# ── layout constants ──────────────────────────────────────────────────────────
CX  = [2.4, 6.8, 11.2, 15.6]   # col centres: evenly spaced by 4.4
MID = 9.0                      # perfectly centred between CX[0] and CX[3]

BH  = 1.0   # universal standard box height
GBW = 6.0   # general box width (specifically for the beige panels)
BW  = 4.2   # universal standard box width (increased horizontally)
CBW = 3.2   # column box width (specifically for green and purple panels)
GAP = 0.8   # standard vertical gap between connected boxes

# ── Y cursor (top → bottom) ───────────────────────────────────────────────────
y = FIG_H - 1.2

# ── 1. Data collection (with period as subtitle) ──────────────────────────────
box(ax, MID, y, GBW, BH,
    "Data collection",
    subs=["Jan 2000 – Dec 2025"],
    style=GRAY)
y_prev = y - BH/2
y -= BH + GAP

# ── 2. EDA ────────────────────────────────────────────────────────────────────
arrow(ax, MID, y_prev, MID, y + BH/2)
box(ax, MID, y, GBW, BH,
    "Exploratory data analysis",
    subs=["TS plots · ACF/PACF · Seasonal subseries"],
    style=GRAY, fontsize=20)
y_prev = y - BH/2
y -= BH + GAP

# ── 3. Data processing (stationarity + cointegration + standardisation) ───────
arrow(ax, MID, y_prev, MID, y + BH/2)
box(ax, MID, y, GBW, BH,
    "Data processing",
    subs=["Stationarity · Cointegration · Standardisation"],
    style=GRAY)
y_prev = y - BH/2
y -= BH + GAP

# ── 4. Train-test split ───────────────────────────────────────────────────────
arrow(ax, MID, y_prev, MID, y + BH/2)
box(ax, MID, y, GBW, BH,
    "Train / Test split",
    subs=["Train: 2000 – 2023 · Test: 2024 – 2025"],
    style=GRAY)
y_fork = y - BH/2
y -= BH + GAP

# ── fork to 4 columns ─────────────────────────────────────────────────────────
y_col_top = y
vline(ax, MID, y_fork, y_fork - GAP/2)
hline(ax, CX[0], CX[3], y_fork - GAP/2)
for cx in CX:
    arrow(ax, cx, y_fork - GAP/2, cx, y_col_top + BH/2)

# ── 4 column headers ──────────────────────────────────────────────────────────
for i, (label, style) in enumerate([
    ("Univariate\ntime series",        BLUE_HDR),
    ("Univariate\nmachine learning",   TEAL_HDR),
    ("Multivariate\ntime series",      BLUE_HDR),
    ("Multivariate\nmachine learning", TEAL_HDR),
]):
    box(ax, CX[i], y, CBW, BH, label, style=style)
y_h_bot = y - BH/2

# ── model definitions ─────────────────────────────────────────────────────────
# Each entry: (main label, subtitle or None)
uni_ts_models = [
    ("Holt-Winters (add.)",  "Residual diagnostics"),
    ("Holt-Winters (mult.)", "Residual diagnostics"),
    ("SETAR",                "Residual diagnostics"),
    ("Theta",                "Residual diagnostics"),
    ("LLAR",                 "Residual diagnostics"),
    ("TBATS",                "Residual diagnostics"),
]
uni_ml_models = [
    ("Ridge regression", "Optuna · 5-fold CV · Bootstrapping"),
    ("Random forest",    "Optuna · 5-fold CV · Bootstrapping"),
    ("XGBoost",          "5-fold CV"),
    ("LightGBM",         "5-fold CV"),
    ("LSTM",             "Bootstrapping"),
]
multi_ts_models = [
    ("ARDL", "Residual diagnostics"),
]
multi_ml_models = [
    ("Ridge regression", "Optuna · 5-fold CV · Bootstrapping"),
    ("Random forest",    "Optuna · 5-fold CV"),
    ("XGBoost",          "Optuna · 5-fold CV · Bootstrapping"),
    ("LightGBM",         "Optuna · 5-fold CV · Bootstrapping"),
    ("LSTM",             "Bootstrapping"),
]

# ── draw model columns ────────────────────────────────────────────────────────
MODEL_GAP  = 0.5   # specific smaller gap between stacked model boxes

def draw_model_column(ax, cx, models, start_y, style, entry_y):
    arrow(ax, cx, entry_y, cx, start_y + BH/2)
    y = start_y
    for idx, (label, sub) in enumerate(models):
        box(ax, cx, y, CBW, BH, label,
            subs=[sub] if sub else None,
            style=style, fontsize=20, subfontsize=14)
        if idx < len(models) - 1:
            y_bot = y - BH/2
            arrow(ax, cx, y_bot, cx, y_bot - MODEL_GAP)
            y -= BH + MODEL_GAP
        else:
            y -= BH/2
    return y   # bottom of last box

y_models_top = y_h_bot - GAP - BH/2

bot0 = draw_model_column(ax, CX[0], uni_ts_models,  y_models_top, BLUE, y_h_bot)
bot1 = draw_model_column(ax, CX[1], uni_ml_models,  y_models_top, TEAL,   y_h_bot)
bot2 = draw_model_column(ax, CX[2], multi_ts_models, y_models_top, BLUE, y_h_bot)
bot3 = draw_model_column(ax, CX[3], multi_ml_models, y_models_top, TEAL,   y_h_bot)

# ── converge → forecast evaluation ───────────────────────────────────────────
min_bot = min(bot0, bot1, bot2, bot3)
y_join = min_bot - GAP/2
y_eval = min_bot - GAP - BH/2

hline(ax, CX[0], CX[3], y_join)
for i, cx in enumerate(CX):
    bot_val = [bot0, bot1, bot2, bot3][i]
    vline(ax, cx, bot_val, y_join)
arrow(ax, MID, y_join, MID, y_eval + BH/2)

box(ax, MID, y_eval, GBW, BH,
    "Forecast evaluation",
    subs=["RMSE · MAE · MAPE · MASE"],
    style=GRAY)
y_eval_bot = y_eval - BH/2

# ── Diebold-Mariano (two parallel branches) ───────────────────────────────────
y_bif  = y_eval_bot - GAP/2
y_dm   = y_eval_bot - GAP - BH/2
dm_gap = (CX[2] - CX[1]) - CBW  # perfectly preserve the exact gap size between columns
dm_lx  = MID - (GBW + dm_gap) / 2
dm_rx  = MID + (GBW + dm_gap) / 2

vline(ax, MID,   y_eval_bot, y_bif)
hline(ax, dm_lx, dm_rx,      y_bif)
arrow(ax, dm_lx, y_bif, dm_lx, y_dm + BH/2)
arrow(ax, dm_rx, y_bif, dm_rx, y_dm + BH/2)

box(ax, dm_lx, y_dm, GBW, BH, "Diebold-Mariano test", subs=["Univariate models"],   style=PURPLE)
box(ax, dm_rx, y_dm, GBW, BH, "Diebold-Mariano test", subs=["Multivariate models"], style=PURPLE)
y_dm_bot = y_dm - BH/2

# ── top 3 selection ───────────────────────────────────────────────────────────
y_bif2 = y_dm_bot - GAP/2
y_sel  = y_dm_bot - GAP - BH/2

vline(ax, dm_lx, y_dm_bot, y_bif2)
vline(ax, dm_rx, y_dm_bot, y_bif2)
hline(ax, dm_lx, dm_rx, y_bif2)
arrow(ax, MID, y_bif2, MID, y_sel + BH/2)

box(ax, MID, y_sel, GBW, BH,
    "Top 3 models",
    subs=["Best univariate · Best multivariate"],
    style=GRAY)
y_sel_bot = y_sel - BH/2

# ── combined forecast ─────────────────────────────────────────────────────────
y_cf = y_sel_bot - GAP - BH/2
arrow(ax, MID, y_sel_bot, MID, y_cf + BH/2)
box(ax, MID, y_cf, GBW, BH,
    "Combined forecast",
    subs=["Mean of top 3 forecasts"],
    style=GRAY)
y_cf_bot = y_cf - BH/2

# ── save ──────────────────────────────────────────────────────────────────────
plt.tight_layout(pad=0)
plt.savefig("graph/research_process_diagram.png",
            dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
print("Saved.")


























# import matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
# import matplotlib.patches as mpatches
# from matplotlib.patches import FancyArrowPatch

# # ── canvas ────────────────────────────────────────────────────────────────────
# FIG_W, FIG_H = 18, 44
# fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
# ax.set_xlim(0, FIG_W)
# ax.set_ylim(0, FIG_H)
# ax.axis("off")
# fig.patch.set_facecolor("#FAFAF8")

# # ── palette ───────────────────────────────────────────────────────────────────
# GRAY   = dict(fc="#E8E6DE", ec="#8C8A82", tc="#3d3d3a")
# PURPLE = dict(fc="#CECBF6", ec="#534AB7", tc="#26215C")
# TEAL   = dict(fc="#9FE1CB", ec="#0F6E56", tc="#04342C")
# CORAL  = dict(fc="#F5C4B3", ec="#993C1D", tc="#4A1B0C")

# # ── helpers ───────────────────────────────────────────────────────────────────
# def box(ax, x, y, w, h, label, sub=None, style=GRAY, fontsize=16, subfontsize=12):
#     rx, ry, rw, rh = x - w/2, y - h/2, w, h
#     patch = mpatches.FancyBboxPatch(
#         (rx, ry), rw, rh,
#         boxstyle="round,pad=0.04",
#         facecolor=style["fc"], edgecolor=style["ec"], linewidth=0.8, zorder=3
#     )
#     ax.add_patch(patch)
#     if sub:
#         ax.text(x, y + h*0.13, label, ha="center", va="center",
#                 fontsize=fontsize, fontweight="bold", color=style["tc"], zorder=4)
#         ax.text(x, y - h*0.2, sub, ha="center", va="center",
#                 fontsize=subfontsize, color=style["ec"], zorder=4)
#     else:
#         ax.text(x, y, label, ha="center", va="center",
#                 fontsize=fontsize, fontweight="bold", color=style["tc"], zorder=4)

# def arrow(ax, x1, y1, x2, y2, color="#888780"):
#     ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
#                 arrowprops=dict(arrowstyle="-|>", color=color,
#                                 lw=0.9, mutation_scale=10),
#                 zorder=2)

# def hline(ax, x1, x2, y, color="#AAAAAA"):
#     ax.plot([x1, x2], [y, y], color=color, lw=0.8, zorder=1)

# def vline(ax, x, y1, y2, color="#AAAAAA"):
#     ax.plot([x, x], [y1, y2], color=color, lw=0.8, zorder=1)

# # ── column x centres ──────────────────────────────────────────────────────────
# CX = [3.5, 7.5, 11.0, 15.0]   # uni-TS, uni-ML, multi-TS, multi-ML
# MID = FIG_W / 2                # 9.0  (centre for shared boxes)

# BW, BH   = 3.2, 0.7   # standard box dimensions
# MBW, MBH = 5.5, 0.7   # mid-width (shared boxes)
# WBW, WBH = 11.0, 0.7  # wide (full-width shared boxes)
# SBH      = 0.6         # small model box height

# # ── Y positions (top = FIG_H, bottom = 0) ─────────────────────────────────────
# y = FIG_H - 1.2

# # 1. Data collection
# box(ax, MID, y, WBW, BH, "Data collection", style=GRAY)
# y0_dc = y - BH/2

# y -= 1.8
# # 2. Data sources
# # box(ax, 4.5, y, 4.5, BH, "Eurostat", "Unemployment, GDP, Labour Cost Index", style=GRAY)
# # box(ax, 13.5, y, 4.5, BH, "INS Romania", "Inflation rate", style=GRAY)
# # arrow(ax, MID - WBW/2 + 1.5, y0_dc, 4.5 - 0.5, y + BH/2)
# # arrow(ax, MID + WBW/2 - 1.5, y0_dc, 13.5 + 0.5, y + BH/2)
# y_src = y - BH/2

# y -= 1.8
# # 3. Period & split
# box(ax, MID, y, WBW, BH, "Train/Test Split",#Test Split Period: Jan 2000 – Dec 2025",
#     "Train: 2000–2023  ·  Test: 2024–2025", style=GRAY)
# arrow(ax, 4.5, y_src, MID - 1.5, y + BH/2)
# arrow(ax, 13.5, y_src, MID + 1.5, y + BH/2)
# y_prev = y - BH/2

# y -= 1.8
# # 4. EDA
# box(ax, MID, y, WBW, BH, "Exploratory data analysis",
#     "Time series plots  ·  ACF / PACF  ·  Seasonal subseries", style=GRAY)
# arrow(ax, MID, y_prev, MID, y + BH/2)
# y_prev = y - BH/2

# y -= 1.8
# # 5. Stationarity
# box(ax, MID, y, WBW, BH, "Stationarity testing & transformation",
#     "ADF  ·  KPSS  ·  Zivot-Andrews  ·  First differencing", style=GRAY)
# arrow(ax, MID, y_prev, MID, y + BH/2)
# y_prev = y - BH/2

# y -= 1.8
# # 6. Cointegration
# box(ax, MID, y, WBW, BH, "Cointegration test  (multivariate)",
#     "Johansen test  ·  rank = 2  ·  ARDL specification justified", style=GRAY)
# arrow(ax, MID, y_prev, MID, y + BH/2)
# y_prev = y - BH/2

# y -= 1.8
# # 7. Split label
# #box(ax, MID, y, MBW, BH, "Split into univariate / multivariate tracks", style=GRAY)
# #arrow(ax, MID, y_prev, MID, y + BH/2)
# y_fork = y - BH/2

# # fork lines to 4 columns
# y -= 1.4
# y_col_start = y
# hline(ax, CX[0], CX[3], y_fork)
# for cx in CX:
#     vline(ax, cx, y_fork, y_col_start + 0.15)
#     arrow(ax, cx, y_col_start + 0.15, cx, y_col_start - 0.05)

# # ── 4 column headers ──────────────────────────────────────────────────────────
# y -= 0.2
# y_headers = y
# for i, (label, sub, style) in enumerate([
#     ("Univariate", "time series",       PURPLE),
#     ("Univariate", "machine learning",  TEAL),
#     ("Multivariate", "time series",     PURPLE),
#     ("Multivariate", "machine learning",TEAL),
# ]):
#     box(ax, CX[i], y, BW, BH, label, sub, style=style)
# y_h_bot = y - BH/2

# # ── lag matrix + tuning (ML cols only) ───────────────────────────────────────
# y -= 1.6
# y_lag = y
# for i, (label, sub) in [(1, ("Lag matrix", "12 monthly lags")),
#                          (3, ("Lag matrix", "4 quarterly lags"))]:
#     arrow(ax, CX[i], y_h_bot, CX[i], y + BH/2)
#     box(ax, CX[i], y, BW, BH, label, sub, style=TEAL)

# # TS cols skip straight down
# y_ts_pass = y
# for i in [0, 2]:
#     vline(ax, CX[i], y_h_bot, y_ts_pass - BH/2 - 0.1)

# y -= 1.5
# y_tune = y
# for i in [(1, "12 monthly lags"), (3, "4 quarterly lags")]:
#     arrow(ax, CX[i[0]], y_lag - BH/2, CX[i[0]], y + BH/2)
#     box(ax, CX[i[0]], y, BW, BH, "Hyperparameter tuning", "Optuna  ·  5-fold CV", style=TEAL)

# y_tune_bot = y - BH/2

# # ── model rows ────────────────────────────────────────────────────────────────
# y -= 1.5
# y_models_top = y

# uni_ts_models  = ["Holt-Winters (add.)", "Holt-Winters (mult.)", "SETAR", "Theta", "LLAR", "TBATS"]
# uni_ml_models  = ["Ridge regression", "Random forest", "XGBoost", "LightGBM", "LSTM"]
# multi_ts_models = ["ARDL"]
# multi_ml_models = ["Ridge regression", "Random forest", "XGBoost", "LightGBM", "LSTM"]

# def draw_model_column(ax, cx, models, start_y, style, entry_y):
#     arrow(ax, cx, entry_y, cx, start_y + SBH/2)
#     y = start_y
#     for m in models:
#         box(ax, cx, y, BW, SBH, m, style=style, fontsize=14)
#         if m != models[-1]:
#             arrow(ax, cx, y - SBH/2, cx, y - SBH/2 - 0.45 + SBH/2)
#         y -= SBH + 0.45
#     return y + SBH/2   # bottom of last box

# # TS cols enter from where vertical pass-through stopped
# ts_entry_y = y_ts_pass - BH/2
# ml_entry_y = y_tune_bot

# bot0 = draw_model_column(ax, CX[0], uni_ts_models,  y_models_top, PURPLE, ts_entry_y)
# bot1 = draw_model_column(ax, CX[1], uni_ml_models,  y_models_top, TEAL,   ml_entry_y)
# bot2 = draw_model_column(ax, CX[2], multi_ts_models, y_models_top, PURPLE, ts_entry_y)
# bot3 = draw_model_column(ax, CX[3], multi_ml_models, y_models_top, TEAL,   ml_entry_y)

# # ── residual diagnostics (TS) & bootstrap bagging (ML) ───────────────────────
# y_diag = min(bot0, bot1, bot2, bot3) - 1.0

# for i, (label, sub, style, bot) in enumerate([
#     ("Residual diagnostics", "Serial correlation  ·  Heteroscedasticity", PURPLE, bot0),
#     ("Bootstrap bagging",    "100 estimators",                            TEAL,   bot1),
#     ("Residual diagnostics", "Serial correlation  ·  Heteroscedasticity", PURPLE, bot2),
#     ("Bootstrap bagging",    "100 estimators",                            TEAL,   bot3),
# ]):
#     arrow(ax, CX[i], bot, CX[i], y_diag + BH/2)
#     box(ax, CX[i], y_diag, BW, BH, label, sub, style=style)

# y_diag_bot = y_diag - BH/2

# # ── converge to forecast evaluation ──────────────────────────────────────────
# y_eval = y_diag_bot - 1.4
# hline(ax, CX[0], CX[3], y_diag_bot - 0.6)
# for cx in CX:
#     vline(ax, cx, y_diag_bot, y_diag_bot - 0.6)
# arrow(ax, MID, y_diag_bot - 0.6, MID, y_eval + BH/2)

# box(ax, MID, y_eval, WBW, BH, "Forecast evaluation",
#     "RMSE  ·  MAE  ·  MAPE  ·  MASE", style=GRAY)
# y_eval_bot = y_eval - BH/2

# # ── Diebold-Mariano (two branches) ───────────────────────────────────────────
# y_dm = y_eval_bot - 1.4
# dm_left  = MID - 3.5
# dm_right = MID + 3.5

# vline(ax, MID, y_eval_bot, y_eval_bot - 0.6)
# hline(ax, dm_left, dm_right, y_eval_bot - 0.6)
# vline(ax, dm_left,  y_eval_bot - 0.6, y_dm + BH/2 + 0.05)
# vline(ax, dm_right, y_eval_bot - 0.6, y_dm + BH/2 + 0.05)
# arrow(ax, dm_left,  y_dm + BH/2 + 0.05, dm_left,  y_dm + BH/2)
# arrow(ax, dm_right, y_dm + BH/2 + 0.05, dm_right, y_dm + BH/2)

# box(ax, dm_left,  y_dm, 4.5, BH, "Diebold-Mariano test", "Univariate models",   style=CORAL)
# box(ax, dm_right, y_dm, 4.5, BH, "Diebold-Mariano test", "Multivariate models", style=CORAL)
# y_dm_bot = y_dm - BH/2

# # ── top 3 selection ───────────────────────────────────────────────────────────
# y_sel = y_dm_bot - 1.4
# hline(ax, dm_left, dm_right, y_dm_bot - 0.6)
# vline(ax, dm_left,  y_dm_bot, y_dm_bot - 0.6)
# vline(ax, dm_right, y_dm_bot, y_dm_bot - 0.6)
# arrow(ax, MID, y_dm_bot - 0.6, MID, y_sel + BH/2)

# box(ax, MID, y_sel, WBW, BH, "Top 3 model selection",
#     "Best univariate  ·  Best multivariate", style=GRAY)
# y_sel_bot = y_sel - BH/2

# # ── combined forecast ─────────────────────────────────────────────────────────
# y_cf = y_sel_bot - 1.4
# arrow(ax, MID, y_sel_bot, MID, y_cf + BH/2)
# box(ax, MID, y_cf, WBW, BH, "Combined forecast",
#     "Mean of top 3 model projections", style=GRAY)

# # ── legend ────────────────────────────────────────────────────────────────────
# legend_y = y_cf - BH/2 - 0.7
# legend_items = [
#     (GRAY,   "Shared / general step"),
#     (PURPLE, "Time series track"),
#     (TEAL,   "Machine learning track"),
#     (CORAL,  "Statistical significance test"),
# ]
# lx = MID - 5.5
# for style, label in legend_items:
#     patch = mpatches.FancyBboxPatch((lx, legend_y - 0.18), 0.55, 0.35,
#                                      boxstyle="round,pad=0.03",
#                                      facecolor=style["fc"], edgecolor=style["ec"],
#                                      linewidth=0.7, zorder=3)
#     ax.add_patch(patch)
#     ax.text(lx + 0.7, legend_y, label, va="center", fontsize=12,
#             color="#3d3d3a", zorder=4)
#     lx += 4.0

# # ── save ──────────────────────────────────────────────────────────────────────
# plt.tight_layout(pad=0)
# plt.savefig("graph/research_process_diagram.png",
#             dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
# print("Saved.")
