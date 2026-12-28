# Project Structure (Discussion Draft)

Proposed layout for the NBA prediction project.

## Proposed Structure

```
nba-predictor/
├── README.md              # Project overview, structure, how to run
├── requirements.txt       # Pinned library versions
├── config.py              # Season splits, paths, number of simulations, random seed, Elo params
├── main.py                # Entry point, runs each pipeline step
├── app.py                 # Live app showing simulation results (presentation day)
│
├── data/
│   ├── raw/               # Raw seasons downloaded from nba_api
│   ├── processed/         # Cleaned data and the final feature dataset
│   ├── predictions/       # Game win probabilities for the current season
│   └── simulations/       # Simulation outputs (standings, playoff odds)
│
├── models/                # Saved trained models + final feature list
│
├── src/
│   ├── plots.py           # All plotting functions
│   ├── download.py        # Downloads all seasons into data/raw
│   ├── clean.py           # Cleans seasons, merges games, handles NBA Cup games
│   ├── elo.py             # Elo rating calculation
│   ├── rolling.py         # Rolling / season-to-date stats up to each game
│   ├── features.py        # Assembles final feature dataset             
│   ├── selection.py       # Feature selection pipeline                  
│   ├── train.py           # Training pipelines for ML models (+ calibration)
│   ├── evaluate.py        # Metrics, scoring models on the test set
│   ├── predict.py         # Predict new games with the saved models
│   └── simulate.py        # Simulation of the remaining season          
│
├── notebooks/
│   └── eda.ipynb          # Exploratory analysis on the training set
│
├── tests/                 # leakage checks for features
│
└── report/                # LaTeX report
    └── figures/           # plots.py saves figures here
```

## Pipeline Flow

```
download → clean → elo → rolling → features → selection → train → evaluate → predict → simulate → app
```

`elo.py` and `rolling.py` each compute team-level quantities up to every game. `features.py` then merges them with context features (home/away, rest days, back-to-backs, home-minus-away differences) into the final dataset.

Each step reads the output of the previous one, so `main.py` can run the whole chain or a single step (e.g. `python main.py --step features`).

## Open Questions

### 1. Shared feature logic for training and simulation

In simulation, features must be updated after each simulated game. If `rolling.py` and `features.py` only build one big historical table, we would need to rewrite that logic for `simulate.py`, and the two versions could drift apart.

**Proposal:** keep a running "team state" (Elo, rolling stats, last game date) that updates game by game. The same code builds the historical dataset and drives the simulation.

**`rolling.py` rules:**

- Every value for a game uses only games played *before* it (compute, then shift by one game).
- Windows are configurable in `config.py` (e.g. last 5, 10, 20 games, plus season-to-date).
- Early-season games (few prior games in the window) need a policy: blend with previous-season values, or use a minimum number of games.
- Rolling windows should not cross into a new season unless we decide that deliberately.

### 2. How dynamic should the simulation be?

- **Static:** precompute win probabilities for all remaining games from today's stats, then sample outcomes. Fast and simple, but ignores how simulated results change the teams.
- **Dynamic:** re-predict as simulated games are played. More realistic but slower over thousands of runs.
- **Middle path:** re-predict once per game day in batches.

### 3. NBA Cup games in `clean.py`

Need to verify how these are tagged in the API before removing anything. Most Cup games count toward the regular season record; only the championship game does not (to be verified).

### 4. Elo parameters

K-factor, home-court advantage, and regression to the mean between seasons should live in `config.py` and be tuned on the validation set.

### 5. Feature selection approach (`selection.py`)

Dataset is modest (~1,200 games per season) with many correlated features.

**Built in #20:**

1. `ColumnFilter`, the first step of a model's Pipeline, drops constant columns (`neutral_site` is constant in training) and near-copies: absolute correlation above 0.9, the first column of a pair stays. On the training seasons 233 inputs become 168.
2. Model-based selection as the next Pipeline step: scikit-learn's RFE for models with coefficients or importances, `PermutationSelector` (permutation importance, judged on the last 15% of the training rows) for the others. Each model gets its own list.
3. Because the steps are inside the Pipeline, they are refitted on the training rows of every fold. Validation is an expanding window by season, never random folds (`evaluate.season_folds`).
4. Save the final feature list to `models/` so `predict.py` uses exactly the same features (with the models, #21).

Comparing feature *groups* (Elo only, + rolling form, + rest/schedule, + advanced stats) is a notebook experiment in #22.

Selection uses train and validation seasons only, never the test season.

### 6. Calibration placement

Fit calibration in `train.py` (on validation data); `evaluate.py` only reports results.

## Task Split (to fill in)

| Module                  | Owner | Status |
| ----------------------- | ----- | ------ |
| download.py             | [@Nikos25K](https://github.com/Nikos25K) | Done |
| clean.py                | [@Nikos25K](https://github.com/Nikos25K) | Done |
| elo.py                  | [@orestis-koutroumpas](https://github.com/orestis-koutroumpas) | Done |
| rolling.py              | [@Nikos25K](https://github.com/Nikos25K) | Done |
| features.py             | [@orestis-koutroumpas](https://github.com/orestis-koutroumpas) | Done |
| selection.py            | [@orestis-koutroumpas](https://github.com/orestis-koutroumpas) | Done |
| evaluate.py             | [@orestis-koutroumpas](https://github.com/orestis-koutroumpas) | Done |
| train.py                | [@Nikos25K](https://github.com/Nikos25K) | To do |
| predict.py, simulate.py |       |        |
| app.py                  |       |        |
| report                  |       |        |

## Decisions Log

| Date | Decision | Agreed by |
| ---- | -------- | --------- |
| 2026-12-13 | One cleaned file per season, one row per game. `PFD` and the team rebound percentages are not used | orestis-koutroumpas |
| 2026-12-15 | Elo uses the margin of victory, no home bonus on neutral sites, and is pulled 25% to 1500 between seasons. The parameters are starting values, not tuned yet | orestis-koutroumpas |
| 2026-12-15 | Rolling windows restart each season, the previous season is kept in separate `_prev` columns. Rest and back-to-backs are computed in `rolling.py` | both |
| 2026-12-16 | Empty windows at a season opener are filled with last season's value, pulled 25% to the league average | orestis-koutroumpas |
| 2026-12-16 | Warm-up 2000-01 to 2004-05, train 2005-06 to 2022-23, validation 2023-24 and 2024-25, test 2025-26 | orestis-koutroumpas |
| 2026-12-20 | Head-to-head covers the current and previous season only, computed in `rolling.py` | orestis-koutroumpas |
| 2026-12-20 | Each team gets its current win or loss streak of the season (`home_streak`, `away_streak`, `diff_streak`) | orestis-koutroumpas |
| 2026-12-28 | Models are compared by log loss; the Brier score, ROC AUC and accuracy are reported next to it | orestis-koutroumpas |
| 2026-12-28 | Validation is an expanding window by season: seven folds, 2018-19 to 2024-25, each trained on every earlier season from 2005-06. The test season is in no fold | orestis-koutroumpas |
| 2026-12-28 | Features are chosen by two model-free filters (constant columns, near-copies above 0.9 correlation), then RFE or permutation importance for each model, always on training rows only | orestis-koutroumpas |
