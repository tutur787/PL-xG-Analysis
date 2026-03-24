"""
xg_model.py  (StatsBomb edition)
----------------------------------
Trains a logistic regression xG model from StatsBomb shot features,
benchmarks it against StatsBomb's own xG values, and outputs evaluation
metrics + a comparison ROC curve.

Features used (all derivable from StatsBomb event data):
  - distance_m        : distance from goal (metres)
  - dist_sq           : distance² (captures non-linear drop-off)
  - angle_deg         : shot angle (degrees, 0-180)
  - is_header         : 1 if body_part == Head
  - is_under_pressure : 1 if under_pressure == True  ← new vs synthetic version
  - is_open_play      : 1 if play_pattern == Regular Play
  - is_fast_break     : 1 if play_pattern == From Counter
  - is_set_piece      : 1 if shot_type == Free Kick / Corner / Throw-in
  - is_penalty        : 1 if shot_type == Penalty

REQUIRED COLUMNS in shots.csv
  goal            : int (1 = goal)
  xg              : float (StatsBomb xG — used only for benchmarking, NOT as a feature)
  distance_m      : float
  angle_deg       : float
  body_part       : str  e.g. "Head", "Right Foot", "Left Foot"
  shot_type       : str  e.g. "Open Play", "Penalty", "Free Kick"

OPTIONAL COLUMNS (used if present)
  under_pressure  : bool / 0|1
  play_pattern    : str  (StatsBomb play pattern name)
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
FIGS = ROOT / "visualizations"
FIGS.mkdir(exist_ok=True)

# ── Load & normalise data ─────────────────────────────────────────────────────
df = pd.read_csv(DATA / "shots.csv")
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Resolve goal column
if "goal" not in df.columns:
    if "shot_outcome" in df.columns:
        df["goal"] = (df["shot_outcome"].str.strip().str.lower() == "goal").astype(int)
    else:
        raise KeyError("shots.csv must contain 'goal' or 'shot_outcome'.")

# Resolve xG column (StatsBomb's own — for benchmarking only)
if "xg" not in df.columns:
    for candidate in ("shot_statsbomb_xg", "xg_statsbomb", "expected_goals"):
        if candidate in df.columns:
            df["xg"] = df[candidate]
            break
    else:
        raise KeyError("shots.csv must contain an xG column.")

df["goal"] = pd.to_numeric(df["goal"], errors="coerce").fillna(0).astype(int)
df["xg"]   = pd.to_numeric(df["xg"],   errors="coerce").fillna(0).clip(0, 1)

# ── Feature engineering ───────────────────────────────────────────────────────

# Body part
if "body_part" in df.columns:
    body = df["body_part"].str.strip().str.lower()
else:
    body = pd.Series("right foot", index=df.index)

df["is_header"] = body.str.contains("head").astype(int)

# Under pressure  (StatsBomb records this as a boolean column)
if "under_pressure" in df.columns:
    df["is_under_pressure"] = (
        df["under_pressure"]
        .fillna(False)
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
        .astype(int)
    )
else:
    df["is_under_pressure"] = 0   # not available — treated as unknown / no pressure

# Play pattern  (StatsBomb: "Regular Play", "From Counter", "From Corner", etc.)
if "play_pattern" in df.columns:
    pattern = df["play_pattern"].str.strip().str.lower().fillna("")
    df["is_open_play"]  = pattern.str.contains("regular").astype(int)
    df["is_fast_break"] = pattern.str.contains("counter").astype(int)
else:
    # Fall back to shot_type-based approximation
    stype = df.get("shot_type", pd.Series("open play", index=df.index)) \
              .str.strip().str.lower().fillna("")
    df["is_open_play"]  = stype.str.contains("open").astype(int)
    df["is_fast_break"] = stype.str.contains("counter").astype(int)

# Shot type flags
stype = df.get("shot_type", pd.Series("open play", index=df.index)) \
          .str.strip().str.lower().fillna("")
df["is_penalty"]   = stype.str.contains("penalty").astype(int)
df["is_set_piece"] = stype.str.contains("free|corner|throw").astype(int)

# Non-linear distance
df["dist_sq"] = df["distance_m"].clip(1, 50) ** 2

# Drop rows missing core spatial features
df = df.dropna(subset=["distance_m", "angle_deg"])

# ── Feature set ───────────────────────────────────────────────────────────────
FEATURES = [
    "distance_m", "dist_sq", "angle_deg",
    "is_header", "is_under_pressure",
    "is_open_play", "is_fast_break",
    "is_set_piece", "is_penalty",
]
TARGET = "goal"

X = df[FEATURES].fillna(0)
y = df[TARGET]

# ── Model ─────────────────────────────────────────────────────────────────────
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf",    LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

auc_cv    = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc")
brier_cv  = cross_val_score(pipe, X, y, cv=cv, scoring="neg_brier_score")
logloss_cv = cross_val_score(pipe, X, y, cv=cv, scoring="neg_log_loss")

print("=" * 60)
print("xG Logistic Regression Model — 5-Fold CV Results")
print("=" * 60)
print(f"  ROC-AUC  : {auc_cv.mean():.4f} ± {auc_cv.std():.4f}")
print(f"  Brier    : {-brier_cv.mean():.4f} ± {brier_cv.std():.4f}")
print(f"  Log-Loss : {-logloss_cv.mean():.4f} ± {logloss_cv.std():.4f}")
print()

# Fit on full dataset for inspection and benchmarking
pipe.fit(X, y)
coef = pipe.named_steps["clf"].coef_[0]

print("Feature Coefficients (standardised):")
for feat, c in sorted(zip(FEATURES, coef), key=lambda x: abs(x[1]), reverse=True):
    bar  = "█" * max(1, int(abs(c) * 12))
    sign = "+" if c >= 0 else "-"
    print(f"  {feat:<22}  {sign}{abs(c):.3f}  {bar}")
print()

# ── Benchmark our model vs StatsBomb xG ───────────────────────────────────────
y_prob_our = pipe.predict_proba(X)[:, 1]
y_prob_sb  = df["xg"].values  # StatsBomb xG — not used as a feature above

auc_our = roc_auc_score(y, y_prob_our)
auc_sb  = roc_auc_score(y, y_prob_sb)
brier_our = brier_score_loss(y, y_prob_our)
brier_sb  = brier_score_loss(y, y_prob_sb)

print("=" * 60)
print("Model Comparison — Full Dataset")
print("=" * 60)
print(f"  {'Model':<28} {'AUC':>8}  {'Brier':>8}")
print(f"  {'-'*28} {'-'*8}  {'-'*8}")
print(f"  {'Our Logistic Regression':<28} {auc_our:>8.4f}  {brier_our:>8.4f}")
print(f"  {'StatsBomb xG (benchmark)':<28} {auc_sb:>8.4f}  {brier_sb:>8.4f}")

# ── ROC Curve comparison figure ───────────────────────────────────────────────
BG    = "#0d0f14"
BG2   = "#13161e"
A1    = "#00d4aa"
A2    = "#ff6b35"
A3    = "#c8b8ff"
SUBTEXT = "#7a7f94"
TEXT    = "#e8eaf0"
GRID    = "#1e2230"

fpr_our, tpr_our, _ = roc_curve(y, y_prob_our)
fpr_sb,  tpr_sb,  _ = roc_curve(y, y_prob_sb)

fig, ax = plt.subplots(figsize=(8, 6))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG2)

ax.plot(fpr_our, tpr_our, color=A1, linewidth=2.5,
        label=f"Our Logistic Model  (AUC = {auc_our:.3f})")
ax.fill_between(fpr_our, tpr_our, alpha=0.08, color=A1)

ax.plot(fpr_sb, tpr_sb, color=A2, linewidth=2.5, linestyle="--",
        label=f"StatsBomb xG         (AUC = {auc_sb:.3f})")
ax.fill_between(fpr_sb, tpr_sb, alpha=0.08, color=A2)

ax.plot([0, 1], [0, 1], "--", color=SUBTEXT, linewidth=1.2, label="Random classifier")

ax.set_xlabel("False Positive Rate", fontsize=10, color=TEXT)
ax.set_ylabel("True Positive Rate",  fontsize=10, color=TEXT)
ax.set_title("ROC Curve — Our Model vs StatsBomb xG Benchmark",
             fontsize=12, fontweight="bold", color=TEXT, pad=12)
ax.legend(fontsize=9, framealpha=0.15, edgecolor=GRID)
ax.grid(alpha=0.2)
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
fig.savefig(FIGS / "fig7_roc_curve.png", dpi=160, bbox_inches="tight", facecolor=BG)
plt.close()
print(f"\n  saved → visualizations/fig7_roc_curve.png")

# ── Save enriched CSV ─────────────────────────────────────────────────────────
df["xg_model"] = y_prob_our
df.to_csv(DATA / "shots_with_model_xg.csv", index=False)
print("  saved → data/shots_with_model_xg.csv")