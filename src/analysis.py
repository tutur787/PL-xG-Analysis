"""
analysis.py  (StatsBomb edition)
---------------------------------
Premier League Expected Goals (xG) Analysis
Produces 6 publication-quality figures saved to visualizations/.

Expected input: data/shots.csv built from StatsBomb event data.
Run load_statsbomb.py first to generate that file, OR pass any CSV
that contains the columns listed in REQUIRED COLUMNS below.

REQUIRED COLUMNS in shots.csv
  goal          : int  (1 = goal, 0 = no goal)
  xg            : float  (StatsBomb xG value)
  team          : str
  minute        : int
  shot_type     : str  e.g. "Open Play", "Set Piece", "Penalty", "Free Kick"
  body_part     : str  e.g. "Right Foot", "Left Foot", "Head"
  distance_m    : float  (metres from goal centre)
  angle_deg     : float  (degrees, 0–180)

OPTIONAL COLUMNS (used if present, gracefully skipped if absent)
  under_pressure : bool / 0|1
  play_pattern   : str  (StatsBomb play pattern name)

REQUIRED COLUMNS in players.csv  (only needed for Fig 4)
  player, team, position, minutes, shots, goals, xg, assists, xa
  positions should contain at least some "FWD" and "MID" values.
  If players.csv is absent, Fig 4 is skipped with a warning.

Analyses:
  1. xG vs Actual Goals by team (over/underperformance)
  2. Shot map: distance vs angle coloured by xG
  3. xG timeline (cumulative by minute)
  4. Player xG efficiency scatter (FWD/MID)  ← skipped if no players.csv
  5. Shot type breakdown with conversion rates
  6. xG model calibration curve (StatsBomb xG vs observed)
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from scipy.stats import binomtest
from scipy.ndimage import gaussian_filter1d

warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
FIGS = ROOT / "visualizations"
FIGS.mkdir(exist_ok=True)

# ── Load data ────────────────────────────────────────────────────────────────
shots_df = pd.read_csv(DATA / "shots.csv")

# Normalise column names that StatsBomb sometimes returns differently
shots_df.columns = shots_df.columns.str.strip().str.lower().str.replace(" ", "_")

# Ensure core derived columns exist
if "goal" not in shots_df.columns:
    if "shot_outcome" in shots_df.columns:
        shots_df["goal"] = (shots_df["shot_outcome"]
                            .str.strip().str.lower() == "goal").astype(int)
    else:
        raise KeyError("shots.csv must contain either 'goal' or 'shot_outcome'.")

if "xg" not in shots_df.columns:
    for candidate in ("shot_statsbomb_xg", "xg_statsbomb", "expected_goals"):
        if candidate in shots_df.columns:
            shots_df["xg"] = shots_df[candidate]
            break
    else:
        raise KeyError("shots.csv must contain an xG column "
                       "(xg / shot_statsbomb_xg / expected_goals).")

shots_df["minute"] = pd.to_numeric(shots_df["minute"], errors="coerce").fillna(0).astype(int)
shots_df["xg"]     = pd.to_numeric(shots_df["xg"],     errors="coerce").fillna(0)
shots_df["goal"]   = pd.to_numeric(shots_df["goal"],   errors="coerce").fillna(0).astype(int)

# Clip minutes to 1–90 for timeline (extra time handled separately)
shots_df["minute_90"] = shots_df["minute"].clip(1, 90)

# Optional: players CSV
players_path = DATA / "players.csv"
players_df   = pd.read_csv(players_path) if players_path.exists() else None

# ── Brand palette ─────────────────────────────────────────────────────────────
BG      = "#0d0f14"
BG2     = "#13161e"
ACCENT1 = "#00d4aa"   # teal
ACCENT2 = "#ff6b35"   # orange
ACCENT3 = "#c8b8ff"   # lavender
GRID    = "#1e2230"
TEXT    = "#e8eaf0"
SUBTEXT = "#7a7f94"

mpl.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor":   BG2,
    "axes.edgecolor":   GRID,
    "axes.labelcolor":  TEXT,
    "xtick.color":      SUBTEXT,
    "ytick.color":      SUBTEXT,
    "text.color":       TEXT,
    "grid.color":       GRID,
    "grid.linewidth":   0.5,
    "font.family":      "DejaVu Sans",
    "font.size":        10,
})


def savefig(name: str, fig: plt.Figure):
    p = FIGS / name
    fig.savefig(p, dpi=160, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  saved → {p.relative_to(ROOT)}")


# ════════════════════════════════════════════════════════════════════════════
# FIG 1 — Team xG vs Actual Goals
# ════════════════════════════════════════════════════════════════════════════
print("Rendering Fig 1: Team xG vs Actual Goals…")

team_agg = (
    shots_df.groupby("team")
    .agg(xg_for=("xg", "sum"), goals_for=("goal", "sum"), shots=("goal", "count"))
    .reset_index()
    .rename(columns={"team": "team_name"})
    .sort_values("xg_for", ascending=True)
)

fig, ax = plt.subplots(figsize=(10, max(6, len(team_agg) * 0.42)))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG2)

y     = np.arange(len(team_agg))
bar_h = 0.35

ax.barh(y + bar_h / 2, team_agg["xg_for"],    bar_h, color=ACCENT1, alpha=0.85, label="xG (Expected)")
ax.barh(y - bar_h / 2, team_agg["goals_for"], bar_h, color=ACCENT2, alpha=0.85, label="Goals (Actual)")

ax.set_yticks(y)
ax.set_yticklabels(team_agg["team_name"], fontsize=9)
ax.set_xlabel("Goals / xG (Season Total)", fontsize=10)
ax.set_title("Team Attacking Output — xG vs Actual Goals",
             fontsize=13, fontweight="bold", pad=14, color=TEXT)
ax.legend(loc="lower right", framealpha=0.15, edgecolor=GRID, fontsize=9)
ax.grid(axis="x", alpha=0.3)
ax.spines[["top", "right", "left", "bottom"]].set_visible(False)

for i, row in enumerate(team_agg.itertuples()):
    d     = row.goals_for - row.xg_for
    color = ACCENT1 if d > 0 else ACCENT2
    sign  = "+" if d >= 0 else ""
    ax.text(max(row.xg_for, row.goals_for) + 0.5, i,
            f"{sign}{d:.1f}", va="center", fontsize=8, color=color, fontweight="bold")

fig.tight_layout()
savefig("fig1_team_xg_vs_goals.png", fig)


# ════════════════════════════════════════════════════════════════════════════
# FIG 2 — Shot Map: distance × angle, coloured by xG
# ════════════════════════════════════════════════════════════════════════════
print("Rendering Fig 2: Shot Map…")

CMAP = LinearSegmentedColormap.from_list(
    "xg", ["#1a1a2e", "#16213e", "#0f3460", "#533483", "#e94560", "#ffdd59"]
)

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
fig.patch.set_facecolor(BG)

vmax = min(shots_df["xg"].quantile(0.97), 0.95)   # robust colour scale

for ax, (is_goal, label, alpha, sz) in zip(
    axes,
    [(0, "No Goal", 0.30, 12), (1, "Goal", 0.85, 45)],
):
    subset = shots_df[shots_df["goal"] == is_goal]
    ax.scatter(
        subset["distance_m"], subset["angle_deg"],
        c=subset["xg"], cmap=CMAP, alpha=alpha,
        s=sz, linewidths=0, vmin=0, vmax=vmax,
    )
    ax.set_xlabel("Distance from Goal (metres)", fontsize=10)
    ax.set_ylabel("Shot Angle (degrees)", fontsize=10)
    ax.set_title(label, fontsize=12, fontweight="bold", color=TEXT)
    ax.set_facecolor(BG2)
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(1, 42)
    ax.set_ylim(0, 135)

cb = fig.colorbar(ScalarMappable(norm=Normalize(0, vmax), cmap=CMAP),
                  ax=axes, shrink=0.7, pad=0.02)
cb.set_label("Expected Goals (xG)", fontsize=9, color=TEXT)
cb.ax.yaxis.set_tick_params(color=SUBTEXT)

fig.suptitle("Shot Map: Distance × Angle coloured by StatsBomb xG",
             fontsize=13, fontweight="bold", y=1.02, color=TEXT)
savefig("fig2_shot_map.png", fig)


# ════════════════════════════════════════════════════════════════════════════
# FIG 3 — Cumulative xG timeline by minute
# ════════════════════════════════════════════════════════════════════════════
print("Rendering Fig 3: xG Timeline…")

min_xg = (
    shots_df.groupby("minute_90")[["xg", "goal"]]
    .sum()
    .reindex(range(1, 91), fill_value=0)
    .reset_index(names="minute")
)
min_xg["cum_xg"]    = min_xg["xg"].cumsum()
min_xg["cum_goal"]  = min_xg["goal"].cumsum()
min_xg["xg_smooth"] = gaussian_filter1d(min_xg["xg"].values.astype(float), sigma=3)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
fig.patch.set_facecolor(BG)

ax1.bar(min_xg["minute"], min_xg["xg"], color=ACCENT3, alpha=0.35, width=1)
ax1.plot(min_xg["minute"], min_xg["xg_smooth"],
         color=ACCENT1, linewidth=2, label="xG (smoothed)")
ax1.set_ylabel("xG per Minute", fontsize=9)
ax1.set_title("xG & Goals Flow by Match Minute",
              fontsize=12, fontweight="bold", pad=10, color=TEXT)
ax1.axvline(45, color=SUBTEXT, linestyle="--", linewidth=1, alpha=0.7, label="Half Time")
ax1.legend(fontsize=8, framealpha=0.15, edgecolor=GRID)
ax1.set_facecolor(BG2)
ax1.grid(alpha=0.2)
ax1.spines[["top", "right", "left", "bottom"]].set_visible(False)

ax2.fill_between(min_xg["minute"], min_xg["cum_xg"],  alpha=0.25, color=ACCENT1)
ax2.fill_between(min_xg["minute"], min_xg["cum_goal"], alpha=0.25, color=ACCENT2)
ax2.plot(min_xg["minute"], min_xg["cum_xg"],  color=ACCENT1, linewidth=2, label="Cumulative xG")
ax2.plot(min_xg["minute"], min_xg["cum_goal"], color=ACCENT2, linewidth=2, label="Cumulative Goals")
ax2.axvline(45, color=SUBTEXT, linestyle="--", linewidth=1, alpha=0.7)
ax2.set_xlabel("Match Minute", fontsize=10)
ax2.set_ylabel("Cumulative Total", fontsize=9)
ax2.legend(fontsize=8, framealpha=0.15, edgecolor=GRID)
ax2.set_facecolor(BG2)
ax2.grid(alpha=0.2)
ax2.spines[["top", "right", "left", "bottom"]].set_visible(False)

fig.tight_layout(h_pad=0.4)
savefig("fig3_xg_timeline.png", fig)


# ════════════════════════════════════════════════════════════════════════════
# FIG 4 — Player xG Efficiency Scatter  (skipped if no players.csv)
# ════════════════════════════════════════════════════════════════════════════
if players_df is not None:
    print("Rendering Fig 4: Player xG Efficiency…")

    outfield = players_df[
        players_df["position"].isin(["FWD", "MID"]) &
        (players_df["minutes"] >= 500) &
        (players_df["xg"] > 0.5)
    ].copy()

    outfield["xg_p90"]    = outfield["xg"]    / (outfield["minutes"] / 90)
    outfield["goals_p90"] = outfield["goals"] / (outfield["minutes"] / 90)
    outfield["shots_p90"] = outfield["shots"] / (outfield["minutes"] / 90)

    fig, ax = plt.subplots(figsize=(11, 8))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG2)

    for pos, color in [("FWD", ACCENT2), ("MID", ACCENT1)]:
        grp = outfield[outfield["position"] == pos]
        ax.scatter(
            grp["xg_p90"], grp["goals_p90"],
            c=color, alpha=0.75,
            s=grp["shots_p90"] * 20,
            label=pos, linewidths=0.4, edgecolors="white",
        )

    lims = [0, outfield[["xg_p90", "goals_p90"]].max().max() * 1.08]
    # Ensure axis limits are finite (not NaN or Inf) to avoid runtime errors
    if not np.all(np.isfinite(lims)):
        lims = [0, 3]
    ax.plot(lims, lims, "--", color=SUBTEXT, linewidth=1.2, alpha=0.8, label="Goals = xG")
    ax.fill_between(lims, lims, lims[1], alpha=0.05, color=ACCENT1)
    ax.text(lims[1] * 0.58, lims[1] * 0.92, "Overperforming xG ↑", fontsize=8, color=ACCENT1, alpha=0.7)
    ax.text(lims[1] * 0.55, lims[1] * 0.42, "Underperforming xG ↓", fontsize=8, color=ACCENT2, alpha=0.7)

    for _, row in outfield.nlargest(8, "goals_p90").iterrows():
        ax.annotate(
            row["player"].split()[-1], (row["xg_p90"], row["goals_p90"]),
            xytext=(5, 4), textcoords="offset points",
            fontsize=7.5, color=TEXT, alpha=0.9,
            path_effects=[pe.withStroke(linewidth=2, foreground=BG2)],
        )

    ax.set_xlim(*lims); ax.set_ylim(*lims)
    ax.set_xlabel("xG per 90 Minutes", fontsize=10)
    ax.set_ylabel("Goals per 90 Minutes", fontsize=10)
    ax.set_title("Player xG Efficiency — Forwards & Midfielders (≥ 500 min)\nBubble size ∝ shots per 90",
                 fontsize=12, fontweight="bold", pad=12, color=TEXT)
    ax.legend(fontsize=9, framealpha=0.15, edgecolor=GRID)
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    savefig("fig4_player_xg_efficiency.png", fig)
else:
    print("  Skipping Fig 4 — no players.csv found in data/")


# ════════════════════════════════════════════════════════════════════════════
# FIG 5 — Shot Type Breakdown
# ════════════════════════════════════════════════════════════════════════════
print("Rendering Fig 5: Shot Type Breakdown…")

# StatsBomb shot types come from shot.type.name — normalise to simple labels
if "shot_type" in shots_df.columns:
    type_col = "shot_type"
elif "shot_type_name" in shots_df.columns:
    type_col = "shot_type_name"
    shots_df["shot_type"] = shots_df[type_col]
    type_col = "shot_type"
else:
    shots_df["shot_type"] = "Open Play"
    type_col = "shot_type"

stype = (
    shots_df.groupby(type_col)
    .agg(shots=("goal", "count"), goals=("goal", "sum"), mean_xg=("xg", "mean"))
    .reset_index()
    .rename(columns={type_col: "shot_type"})
)
stype["conversion"] = stype["goals"] / stype["shots"] * 100
stype = stype.sort_values("shots", ascending=False)

palette = [ACCENT1, ACCENT2, ACCENT3, "#f7c59f", "#a8dadc", "#457b9d"][:len(stype)]

fig, axes = plt.subplots(1, 3, figsize=(14, max(4, len(stype) * 0.6 + 1)))
fig.patch.set_facecolor(BG)

axes[0].barh(stype["shot_type"], stype["shots"],      color=palette, alpha=0.85)
axes[0].set_title("Shot Volume",        fontsize=11, fontweight="bold")
axes[0].set_xlabel("Total Shots")

axes[1].barh(stype["shot_type"], stype["mean_xg"],    color=palette, alpha=0.85)
axes[1].set_title("Mean xG per Shot",   fontsize=11, fontweight="bold")
axes[1].set_xlabel("Mean xG")

axes[2].barh(stype["shot_type"], stype["conversion"], color=palette, alpha=0.85)
axes[2].set_title("Conversion Rate (%)", fontsize=11, fontweight="bold")
axes[2].set_xlabel("Conversion %")

for ax in axes:
    ax.set_facecolor(BG2)
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(left=False)

fig.suptitle("Shot Type Analysis", fontsize=13, fontweight="bold", y=1.01, color=TEXT)
fig.tight_layout()
savefig("fig5_shot_type_breakdown.png", fig)


# ════════════════════════════════════════════════════════════════════════════
# FIG 6 — StatsBomb xG Calibration Curve
# ════════════════════════════════════════════════════════════════════════════
print("Rendering Fig 6: xG Calibration Curve…")

# Use StatsBomb's own xG values (not our model) as the predicted probability
shots_clean = shots_df[shots_df["xg"].between(0.001, 0.999)].copy()
shots_clean["xg_bin"] = pd.cut(shots_clean["xg"], bins=15)

cal = (
    shots_clean.groupby("xg_bin", observed=True)
    .agg(mean_xg=("xg", "mean"), obs_rate=("goal", "mean"), n=("goal", "count"))
    .dropna()
    .reset_index()
)

lo, hi = [], []
for _, row in cal.iterrows():
    k      = max(0, min(int(row["n"]), int(round(row["obs_rate"] * row["n"]))))
    result = binomtest(k, int(row["n"]), p=row["mean_xg"])
    ci     = result.proportion_ci(confidence_level=0.95)
    lo.append(ci.low)
    hi.append(ci.high)
cal["ci_lo"] = lo
cal["ci_hi"] = hi

fig, ax = plt.subplots(figsize=(8, 6))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG2)

ax.plot([0, 1], [0, 1], "--", color=SUBTEXT, linewidth=1.5, label="Perfect calibration")
ax.fill_between(cal["mean_xg"], cal["ci_lo"], cal["ci_hi"],
                alpha=0.2, color=ACCENT1, label="95% CI")
ax.plot(cal["mean_xg"], cal["obs_rate"],
        "o-", color=ACCENT1, linewidth=2, markersize=7,
        markerfacecolor=ACCENT2, markeredgecolor="white", markeredgewidth=0.8,
        label="Observed goal rate")

ax.set_xlabel("StatsBomb xG (predicted probability)", fontsize=10)
ax.set_ylabel("Observed Goal Rate", fontsize=10)
ax.set_title("StatsBomb xG Calibration Curve\n(Reliability Diagram)",
             fontsize=12, fontweight="bold", pad=12, color=TEXT)
ax.legend(fontsize=9, framealpha=0.15, edgecolor=GRID)
xlim = min(cal["mean_xg"].max() * 1.1, 1.0)
ax.set_xlim(0, xlim)
ax.set_ylim(0, min(cal["obs_rate"].max() * 1.15, 1.05))
ax.grid(alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)

savefig("fig6_calibration_curve.png", fig)

print("\nAll figures generated successfully.")