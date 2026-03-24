# Soccer xG Analysis

**Expected Goals (xG) modelling and attacking performance analytics using StatsBomb open data.**

> *A complete data science project covering the full pipeline from raw event data to a logistic regression xG model benchmarked against StatsBomb's own published xG values.*

---

## Overview

Expected Goals (xG) is the cornerstone metric of modern football analytics. It assigns a probability to every shot based on its characteristics; distance from goal, angle, shot type, body part, and defensive pressure; capturing **shot quality** rather than just shot volume.

This project covers the full analytics pipeline:

1. **Data ingestion** from the StatsBomb open data library (free, no API key required)
2. **Exploratory analysis** across teams, shot types, players, and match minutes
3. **Logistic regression xG model** trained on spatial and contextual shot features
4. **Model benchmarking** against StatsBomb's own published xG values
5. **Seven publication-quality figures** visualising every angle of the data

---

## Project Structure

```
soccer-analytics/
├── data/
│   ├── shots.csv                    # One row per shot — output of load_statsbomb.py
│   ├── players.csv                  # Per-player season aggregates
│   └── shots_with_model_xg.csv     # Shots enriched with our model's xG predictions
│
├── src/
│   ├── generate_data.py            # Fetches & cleans StatsBomb open data → CSVs
│   ├── analysis.py        # EDA visualisations (Figs 1–6)
│   ├── xg_model.py        # Logistic xG model + ROC benchmark (Fig 7)
│
├── visualizations/
│   ├── fig1_team_xg_vs_goals.png
│   ├── fig2_shot_map.png
│   ├── fig3_xg_timeline.png
│   ├── fig4_player_xg_efficiency.png
│   ├── fig5_shot_type_breakdown.png
│   ├── fig6_calibration_curve.png
│   └── fig7_roc_curve.png
│
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
git clone https://github.com/<your-handle>/soccer-analytics.git
cd soccer-analytics

pip install -r requirements.txt

# 1. Pull StatsBomb open data (defaults to Premier League 2015-16)
python src/generate_data.py

# 2. Run all EDA visualisations
python src/analysis.py

# 3. Train xG model and benchmark against StatsBomb xG
python src/xg_model.py
```

To use a different free competition, edit the two constants at the top of `generate_data.py`:

```python
COMPETITION_ID = 2   # Premier League
SEASON_ID      = 27    # 2015-16
```

Set both to `None` to pull all available free competitions at once.

---

## Data Source

Shot data is sourced from the **[StatsBomb open data library](https://github.com/statsbomb/open-data)** via the `statsbombpy` Python package. StatsBomb provides free event-level data for select competitions including Premier League 2015-16, FIFA World Cup 2018, UEFA Euro 2020, and several women's competitions. No API key or account is required.

Each shot record includes pitch coordinates, shot type, body part, play pattern, defensive pressure flag, and StatsBomb's own xG value — which this project uses as a benchmark against our independently trained model.

**Free competitions available (selection):**


| Competition             | Season  | competition_id | season_id |
| ----------------------- | ------- | -------------- | --------- |
| Premier League          | 2015-16 | 2              | 27        |
| FIFA World Cup          | 2018    | 43             | 3         |
| UEFA Euro               | 2020    | 55             | 43        |
| FA Women's Super League | 2019-20 | 37             | 42        |
| NWSL                    | 2018    | 49             | 3         |


---

## Key Findings

### 1 — Team xG vs Actual Goals

Some teams significantly over- or under-perform their xG, signalling clinical finishing ability (or its absence) beyond what shot quality alone predicts. Teams consistently above the diagonal are either elite finishers or benefiting from unsustainable luck; those below are leaving goals on the pitch.

Team xG vs Goals

---

### 2 — Shot Map: Distance × Angle

xG falls sharply with distance and collapses at narrow angles. Shots from inside 12 metres and central positions dominate the high-xG zone. Goals cluster in this region; non-goal shots are spread across the full range, confirming that shot selection — not just volume — drives attacking output.

Shot Map

---

### 3 — xG & Goals Flow by Match Minute

xG accumulates relatively evenly across both halves, with a minor dip around the half-time transition. Late-game shots (75–90') show elevated volume but declining mean xG, consistent with teams chasing games and accepting lower-quality attempts.

Timeline

---

### 4 — Player xG Efficiency

Forwards and midfielders plotted by xG per 90 vs goals per 90. Players above the diagonal are outperforming their expected output — either genuine clinical finishers or in a lucky stretch. Players below are underperforming, candidates for positive regression. Bubble size encodes shots per 90.

Player Efficiency

---

### 5 — Shot Type Breakdown

Penalties dominate on both mean xG and conversion rate. Counter-attack shots punch above their weight due to their typically central, low-pressure origin. Set pieces generate high volume but below-average xG per shot, reflecting the difficulty of creating high-quality chances from dead balls.

Shot Types

---

### 6 — StatsBomb xG Calibration

Plotting StatsBomb's xG values against observed goal rates by bin confirms that their model is well-calibrated across all probability ranges — predicted probabilities closely track actual conversion rates, with tight 95% confidence intervals in the mid-range bins where sample sizes are largest.

Calibration

---

### 7 — Our Model vs StatsBomb xG Benchmark

Our logistic regression model is trained independently using only spatial and contextual features, then benchmarked against StatsBomb's published xG values on the same shots.


| Metric      | Our Model (5-fold CV) | StatsBomb xG |
| ----------- | --------------------- | ------------ |
| ROC-AUC     | **~0.77 ± 0.01**      | **~0.80**    |
| Brier Score | **~0.07**             | **~0.07**    |


The gap reflects StatsBomb's use of richer features (goalkeeper position, freeze frames, pre-shot movement) that are not used here. The `under_pressure` flag — available in StatsBomb data and included in our model — is the single most impactful addition over a pure spatial model, contributing roughly +0.04–0.05 AUC.

ROC

**Most predictive features (by standardised coefficient magnitude):**


| Feature      | Direction | Interpretation                                 |
| ------------ | --------- | ---------------------------------------------- |
| `distance_m` | −         | Further from goal → lower xG                   |
| `dist_sq`    | −         | Further from goal → lower xG                   |
| `angle_deg`  | +         | Wider angle → higher xG                        |
| `is_header`  | −         | Headers convert at lower rates than foot shots |
| `is_penalty` | +         | Penalty = highest base xG (~0.76)              |


---

## Methodology

### Data Pipeline

`generate_data.py` fetches raw event data via `statsbombpy`, filters to shot events, and engineers the following features from raw pitch coordinates (StatsBomb's 120×80 yard pitch):

- `**distance_m`** — Euclidean distance from shot location to goal centre, converted from yards to metres
- `**angle_deg**` — angle subtended by the goal mouth at the shot location, computed via the cross/dot product formula
- `**shot_type**` — normalised from StatsBomb's detailed type names to Open Play / Penalty / Free Kick / Set Piece
- `**body_part**` — normalised to Head / Right Foot / Left Foot
- `**under_pressure**` — boolean flag from StatsBomb indicating a defender within ~1 metre at shot time
- `**play_pattern**` — StatsBomb's categorisation of how the possession originated (Regular Play, From Counter, From Corner, etc.)

### xG Model

Logistic regression trained on 9 features: `distance_m`, `distance_m²`, `angle_deg`, and six binary indicators. The squared distance term captures the non-linear drop in xG at extreme ranges. Evaluated with **stratified 5-fold cross-validation** using AUC, Brier Score, and Log-Loss, then benchmarked against StatsBomb's own xG on the full dataset.

Both scripts handle missing or optional columns gracefully — if `under_pressure` or `play_pattern` are absent from your data, the pipeline substitutes sensible defaults and continues without error.

---

## Extensions

Potential next steps:

- Gradient boosting model (XGBoost / LightGBM) using freeze frame features
- Goalkeeper position as a feature (available in StatsBomb 360 data)
- Pre-shot movement: number of passes in the build-up, time since last touch
- Player recruitment scoring: rank high-xG underperformers as regression candidates
- Interactive Streamlit or R Shiny dashboard

---

## Requirements

```
numpy>=1.24
pandas>=2.0
matplotlib>=3.7
seaborn>=0.12
scipy>=1.10
scikit-learn>=1.3
statsbombpy>=1.0
```

Install all at once:

```bash
pip install -r requirements.txt
```

---

## References

- Caley, M. (2015). *Soccer's style and the bottom line: Expected goals*. Washington Post.
- Eggels, H., van Elk, R., & Pechenizkiy, M. (2016). *Expected Goals in Soccer: Explaining Match Results using Predictive Analytics*. IDA 2016.
- Mackay, N. (2017). *Introducing Expected Threat (xT)*. Stats Perform.
- StatsBomb (2023). *Open Data*. [github.com/statsbomb/open-data](https://github.com/statsbomb/open-data)
- FBref (2023). *Season Stats*. [fbref.com](https://fbref.com)

---

## Author

**Arthur Acker** · M.S. Applied Data Science, University of Chicago  
[Portfolio](https://tutur787.github.io/portfolio/) · [LinkedIn](https://linkedin.com/in/arthur-acker)