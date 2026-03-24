"""
generate_data.py (StatsBomb edition)
------------------
Pulls shot data from the StatsBomb open data library and writes:
  data/shots.csv     — one row per shot, ready for analysis.py + xg_model.py
  data/players.csv   — per-player season aggregates, ready for Fig 4

Usage:
  pip install statsbombpy
  python src/generate_data.py

By default this pulls ALL free competitions. To limit to one competition,
set COMPETITION_ID + SEASON_ID below.

Free competitions include (as of 2024):
  competition_id=2,  season_id=44   → Premier League 2003-04
  competition_id=11, season_id=90   → La Liga 2020-21  (Messi's last Barca season)
  competition_id=37, season_id=42   → FA Women's Super League 2019-20
  competition_id=43, season_id=3    → FIFA World Cup 2018
  competition_id=55, season_id=43   → UEFA Euro 2020
  Full list: sb.competitions()
"""

from pathlib import Path
import math
import numpy as np
import pandas as pd

try:
    from statsbombpy import sb
except ImportError:
    raise ImportError(
        "statsbombpy is not installed.\n"
        "Run:  pip install statsbombpy"
    )

# ── Config ────────────────────────────────────────────────────────────────────
# Set both to None to pull ALL free competitions (slower, more data)
COMPETITION_ID = 2   # Premier League
SEASON_ID      = 27  # 2015-16

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

# ── Helpers ───────────────────────────────────────────────────────────────────

def shot_distance(location: list) -> float:
    """Euclidean distance from shot location to goal centre (metres)."""
    if not isinstance(location, list) or len(location) < 2:
        return float("nan")
    # StatsBomb pitch: 120 × 80 yards. Goal centre at (120, 40).
    dx = 120 - location[0]
    dy = 40  - location[1]
    yards = math.hypot(dx, dy)
    return round(yards * 0.9144, 2)   # convert to metres


def shot_angle(location: list) -> float:
    """Angle subtended by the goal mouth from the shot location (degrees)."""
    if not isinstance(location, list) or len(location) < 2:
        return float("nan")
    x, y = location[0], location[1]
    # Goal posts at (120, 36) and (120, 44)
    dx1, dy1 = 120 - x, 36 - y
    dx2, dy2 = 120 - x, 44 - y
    dot   = dx1*dx2 + dy1*dy2
    cross = dx1*dy2 - dy1*dx2
    angle = abs(math.degrees(math.atan2(abs(cross), dot)))
    return round(angle, 2)


def normalise_shot_type(raw: str) -> str:
    """Map StatsBomb shot type names to simple labels."""
    mapping = {
        "open play":  "Open Play",
        "penalty":    "Penalty",
        "free kick":  "Free Kick",
        "corner":     "Set Piece",
        "throw-in":   "Set Piece",
    }
    lower = str(raw).lower().strip()
    for key, val in mapping.items():
        if key in lower:
            return val
    return "Open Play"


def normalise_body_part(raw: str) -> str:
    r = str(raw).lower()
    if "head"  in r: return "Head"
    if "left"  in r: return "Left Foot"
    return "Right Foot"


def normalise_position(raw: str) -> str:
    r = str(raw).lower()
    if any(k in r for k in ("forward","winger","striker","center forward")): return "FWD"
    if any(k in r for k in ("midfield",)):                                   return "MID"
    if any(k in r for k in ("back","defender","centre-back","fullback")):     return "DEF"
    if "keeper" in r or "goalkeeper" in r:                                    return "GK"
    return "MID"


# ── Fetch matches ─────────────────────────────────────────────────────────────
print("Fetching competition list…")
comps = sb.competitions()
free  = comps[comps["match_available_360"].notna() | comps["match_available"].notna()]

if COMPETITION_ID and SEASON_ID:
    target = free[
        (free["competition_id"] == COMPETITION_ID) &
        (free["season_id"]      == SEASON_ID)
    ]
else:
    target = free

print(f"Loading {len(target)} competition-season(s):")
for _, row in target.iterrows():
    print(f"  {row['competition_name']} {row['season_name']}")

all_shots   = []
player_rows = {}   # keyed by (player_id, team)

for _, comp_row in target.iterrows():
    cid = int(comp_row["competition_id"])
    sid = int(comp_row["season_id"])
    print(f"\nFetching matches: {comp_row['competition_name']} {comp_row['season_name']}…")

    try:
        matches = sb.matches(competition_id=cid, season_id=sid)
    except Exception as e:
        print(f"  Could not load matches: {e}")
        continue

    print(f"  {len(matches)} matches found.")

    for _, match in matches.iterrows():
        mid = int(match["match_id"])
        try:
            events = sb.events(match_id=mid, split=False, flatten_attrs=True)
        except Exception:
            continue

        shots = events[events["type"] == "Shot"].copy()
        if shots.empty:
            continue

        shots["goal"]       = (shots.get("shot_outcome", "").str.lower() == "goal").astype(int)
        shots["xg"]         = pd.to_numeric(shots.get("shot_statsbomb_xg", np.nan), errors="coerce")
        shots["distance_m"] = shots["location"].apply(shot_distance)
        shots["angle_deg"]  = shots["location"].apply(shot_angle)
        shots["shot_type"]  = shots.get("shot_type", "Open Play").apply(normalise_shot_type)
        shots["body_part"]  = shots.get("shot_body_part", "Right Foot").apply(normalise_body_part)
        shots["minute"]     = pd.to_numeric(shots.get("minute", 0), errors="coerce").fillna(0).astype(int)

        # Optional enrichment columns
        for col in ("under_pressure", "play_pattern"):
            if col not in shots.columns:
                shots[col] = np.nan

        keep = ["team","player","minute","shot_type","body_part",
                "distance_m","angle_deg","xg","goal",
                "under_pressure","play_pattern"]
        all_shots.append(shots[[c for c in keep if c in shots.columns]])

        # ── Accumulate player stats ──────────────────────────────────────────
        for _, ev in events.iterrows():
            pid  = (str(ev.get("player_id","")), str(ev.get("team","")))
            name = str(ev.get("player","Unknown"))
            team = str(ev.get("team","Unknown"))
            pos  = normalise_position(str(ev.get("position","")))
            if pid not in player_rows:
                player_rows[pid] = dict(
                    player=name, team=team, position=pos,
                    minutes=0, shots=0, goals=0, xg=0.0,
                    assists=0, xa=0.0, apps=0
                )
            r = player_rows[pid]
            r["apps"] += 1
            etype = str(ev.get("type",""))
            if etype == "Shot":
                r["shots"]  += 1
                r["goals"]  += 1 if str(ev.get("shot_outcome","")).lower()=="goal" else 0
                r["xg"]     += float(ev.get("shot_statsbomb_xg", 0) or 0)
            if etype == "Pass" and ev.get("pass_goal_assist"):
                r["assists"] += 1
                r["xa"]      += float(ev.get("pass_xa", 0) or 0)

# ── Write shots CSV ───────────────────────────────────────────────────────────
if not all_shots:
    print("\nNo shot data collected. Check competition IDs or network access.")
else:
    shots_df = pd.concat(all_shots, ignore_index=True)
    shots_df = shots_df.dropna(subset=["distance_m","angle_deg","xg"])
    shots_df.to_csv(DATA / "shots.csv", index=False)
    print(f"\nshots.csv → {len(shots_df):,} rows")
    print(f"  Goal rate  : {shots_df['goal'].mean()*100:.1f}%")
    print(f"  Mean xG    : {shots_df['xg'].mean():.3f}")

# ── Write players CSV ─────────────────────────────────────────────────────────
if player_rows:
    players_df = pd.DataFrame(player_rows.values())
    # Minutes: StatsBomb doesn't expose minutes directly from flatten; approximate
    # via match time by counting rows — good enough for per-90 plots
    players_df["minutes"] = players_df["apps"] * 70 # placeholder; replace with lineup data for accuracy
    players_df.to_csv(DATA / "players.csv", index=False)
    print(f"players.csv → {len(players_df):,} rows")

print("\nDone. Run analysis.py and xg_model.py next.")