# NBA-Predictor

# 🏀 NBA Game Predictor

Machine learning models that predict the outcome of NBA regular season games, plus an app that simulates the remainder of the current regular season.

> **Status:** 🚧 In development. See the [Roadmap](#roadmap).

---

## Table of Contents

- [Overview](#overview)
- [Data](#data)
- [Methodology](#methodology)
  - [Feature Engineering](#feature-engineering)
  - [Train / Validation / Test Split](#train--validation--test-split)
  - [Models](#models)
  - [Evaluation](#evaluation)
- [Season Simulation](#season-simulation)
- [The App](#the-app)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Roadmap](#roadmap)
- [Team](#team)
- [Disclaimer](#disclaimer)
- [Acknowledgements](#acknowledgements)

---

## Overview

The goal of this project is to:

1. **Collect** historical NBA game data using [`nba_api`](https://github.com/swar/nba_api).
2. **Engineer** pre-game features for every regular season game, using only information available *before* tip-off.
3. **Train** machine learning models to predict game outcomes (home win vs. away win) as a probability.
4. **Validate and test** the models on the most recent seasons, respecting time order.
5. **Build an app** that uses the best model to simulate the rest of the current regular season and estimate final standings.

## Data

All data is pulled from the NBA's public stats endpoints through the open-source [`nba_api`](https://github.com/swar/nba_api) Python package.

Planned data sources (endpoints):

| Data                           | Purpose                                    |
| ------------------------------ | ------------------------------------------ |
| Game logs (team level)         | Results, box score stats, home/away, dates |
| Season schedule                | Remaining games to simulate                |
| Standings                      | Season-to-date records and seeding         |
| Advanced team stats (optional) | Offensive/defensive rating, pace, etc.     |

Raw API responses are cached locally in `data/raw/` to avoid repeated calls and rate limiting. Data files are **not** committed to the repository (see `.gitignore`).

## Methodology

### Feature Engineering

Features for each game are computed using **only games played before it** in the same season (plus carry-over information from previous seasons where useful). This prevents data leakage.

Planned feature groups:

- **Season-to-date performance:** win %, points scored/allowed, net rating, eFG%, turnover rate, rebounding rate, pace.
- **Recent form:** rolling averages over the last N games (e.g. 5, 10, 20) and the current win or loss streak.
- **Context:** home/away, days of rest, back-to-back games, games played in the last 7 days.
- **Strength ratings:** Elo rating (or similar) updated after every game.
- **Matchup features:** differences between home and away team stats, head-to-head record over the current and previous season.
- **Early-season handling:** blending previous-season ratings with current-season stats when few games have been played.
- **Later additions (optional):** player availability/injuries, travel distance, roster changes.

Each row in the final dataset represents one game, with features for both teams (or home-minus-away differences) and a target label `home_win` (1/0).

### Train / Validation / Test Split

The split is **chronological**, never random, so the models are always evaluated on seasons they have not seen:

| Set        | Seasons (set in `config.py`) | Role                                                  |
| ---------- | ---------------------------- | ----------------------------------------------------- |
| Warm-up    | 2000-01 → 2004-05            | Build the Elo ratings and history, not used by models |
| Train      | 2005-06 → 2022-23            | Fit the models                                        |
| Validation | 2023-24 and 2024-25          | Tune hyperparameters, select features and models      |
| Test       | 2025-26                      | Final, untouched performance estimate                 |
| Simulation | 2026-27 (current)            | Features built up to today, remaining games simulated |

Features for every game in every season are built "up to that game", as described above.

Models are validated with an **expanding window by season**: each season from 2018-19 to 2024-25 is scored by a model fitted on every season before it (seven folds, `VALIDATION_FOLDS` in `config.py`). The test season is in no fold.

### Models

Models are compared from simple to complex, all on the same seven validation folds:

- **Baselines:** always predict home team; Elo-only prediction.
- **Logistic Regression** (L1 or L2)
- **Naive Bayes** (Gaussian)
- **Random Forest**
- **Gradient Boosting** (scikit-learn's `HistGradientBoostingClassifier`, so no extra library)
- **Neural network** (scikit-learn's `MLPClassifier`)

Each model is a scikit-learn Pipeline that takes the full row of inputs: the column filter, a scaler where the model needs one, a selection step (RFE, or a small forest for the tree models), then the model. Its settings, including how many columns the selection keeps, are tuned with a random search on the validation folds (`src/train.py`, ranges in `config.py`).

Probabilities are **calibrated** (Platt scaling or isotonic regression, learnt from later games inside the training seasons) because the simulation depends on reliable win probabilities, not just correct labels. A calibrated version is kept only when it lowers the log loss.

Mean of the seven validation seasons:

| Model                     | Log loss | Accuracy |
| ------------------------- | -------- | -------- |
| Logistic regression       | 0.6229   | 64.9%    |
| Neural network            | 0.6246   | 65.0%    |
| Gradient boosting         | 0.6255   | 64.8%    |
| Random forest             | 0.6265   | 64.8%    |
| Naive Bayes               | 0.6338   | 64.1%    |
| Elo only (baseline)       | 0.6376   | 64.0%    |
| Always home (baseline)    | 0.6885   | 55.7%    |

The final model is chosen from these results in #22 and tested once on 2025-26 in #23.

### Evaluation

- **Log loss** decides which model is better; the others are reported next to it
- **Brier score** (quality of probabilities)
- **ROC AUC**
- **Accuracy**
- **Calibration table** (predicted against actual home win rate)
- Comparison against baselines and, where possible, accuracy over the course of the season (early-season vs. late-season games)

The two baselines on the seven validation seasons (mean, with the current Elo settings): always picking the home team has a log loss of 0.6885 and an accuracy of 55.7%, Elo alone 0.6376 and 64.0%. `python -m src.evaluate` prints them, season by season.

For reference, always picking the home team is typically right around 58-60% of the time, and strong public models usually land in the mid-60s. Results here will be reported honestly, including negative findings.

## Season Simulation

Once a model is selected, the app simulates the rest of the current regular season:

1. Load the current standings and the remaining schedule.
2. For each remaining game, compute features from the games played so far.
3. Predict the home win probability and sample the outcome.
4. **Update team stats after each simulated game** so later predictions reflect simulated results.
5. Repeat the full process thousands of times (Monte Carlo simulation).

Outputs include:

- Projected final win totals and standings per team
- Playoff and play-in probabilities
- Seed distribution for each team
- Probability of each team finishing with the best record

## The App

A web app (planned stack: **Streamlit**) with these views:

- **Game predictor:** pick a matchup and date, see the predicted win probability.
- **Season simulator:** run the simulation and explore projected standings.
- **Team pages:** form, rating history, and remaining schedule.
- **Model info:** metrics, calibration and feature importance.

## Project Structure

```
config.py           # seasons, paths, Elo, rolling, feature and training settings
src/download.py     # downloads the seasons into data/raw
src/clean.py        # one row per game, one file per season
src/elo.py          # Elo ratings before every game
src/rolling.py      # rolling stats, form and rest before every game
src/features.py     # the final table for the models
src/selection.py    # which columns a model uses: the column filter, RFE and forest selection, fixed columns
src/evaluate.py     # metrics, validation folds, baselines
src/train.py        # model pipelines, tuning, calibration
src/plots.py        # plotting functions
notebooks/          # exploratory analysis
tests/              # tests, including the leakage checks
```

The full plan is in [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md).

## Getting Started

### Prerequisites

- Python 3.10+
- Git

### Installation

```bash
git clone https://github.com/orestis-koutroumpas/nba-predictor.git
cd nba-predictor
 
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
 
pip install -r requirements.txt
```

### Usage

Run from the repository root, in this order. Each step reads the output of the one before.

```bash
python -m src.download   # raw seasons into data/raw (several minutes the first time, cached afterwards)
python -m src.clean      # data/processed/games_<season>.csv, one row per game
python -m src.elo        # adds home_elo and away_elo to the season files
python -m src.rolling    # adds the rolling stats, form and rest columns
python -m src.features   # data/processed/features.csv, the table for the models
python -m src.evaluate   # scores of the two baselines on the validation seasons
python -m src.train      # tunes and scores every model, saves them in a new folder models/runs/<time>/ (about 20 minutes on 4 cores)

python -m pytest         # tests
```

`src.clean` rewrites the season files, so run `elo`, `rolling` and `features` again after it.
`python -m src.train --models logreg boosting --iterations 10 --label short` runs a shorter search on some of the models. Every run has its own folder and never overwrites an earlier one. Each run also draws its charts (calibration, log loss by season, the search, ROC and more) in its `figures/` folder.
The next steps (prediction, simulation and the app) are not written yet.

## Roadmap

- [x] Set up repository and environment
- [x] Data collection pipeline
- [x] Exploratory data analysis
- [x] Feature engineering with leakage tests
- [x] Baseline models (home team, Elo)
- [x] ML models and hyperparameter tuning
- [x] Probability calibration
- [ ] Final evaluation on the test season
- [ ] Season simulation engine
- [ ] Streamlit app
- [ ] Documentation and deployment

## Team

- [@orestis-koutroumpas](https://github.com/orestis-koutroumpas)
- [@Nikos25K](https://github.com/Nikos25K)

## Disclaimer

This project is for educational and research purposes only. It is not affiliated with or endorsed by the NBA. Predictions are probabilistic and should not be used as betting or financial advice.

## Acknowledgements

- [`nba_api`](https://github.com/swar/nba_api) by Swar Patel and contributors for access to NBA data.
