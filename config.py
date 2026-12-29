"""Central configuration. Keep sections separate to avoid merge conflicts."""
from pathlib import Path

# --- Paths ---
ROOT = Path(__file__).parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_PREDICTIONS = ROOT / "data" / "predictions"
DATA_SIMULATIONS = ROOT / "data" / "simulations"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "report" / "figures"

# --- Reproducibility ---
RANDOM_SEED = 42

# --- Download ---
DOWNLOAD_FIRST_SEASON = "2000-01"
DOWNLOAD_LAST_SEASON = None   # None = current season (CURRENT_SEASON, or worked out from today's date)
DOWNLOAD_KINDS = ["games", "base", "advanced", "misc", "scoring", "four_factors"]  # see src/download.py
API_SLEEP_SECONDS = 1.5       # pause between calls
API_TIMEOUT_SECONDS = 60
API_RETRIES = 3

# --- Season splits (by time; season strings like "2005-06") ---
TRAIN_SEASONS = [
    "2005-06", 
    "2006-07",
    "2007-08",
    "2008-09",
    "2009-10",
    "2010-11",
    "2011-12",
    "2012-13",
    "2013-14",
    "2014-15",
    "2015-16",
    "2016-17",
    "2017-18",
    "2018-19",
    "2019-20",
    "2020-21",
    "2021-22",
    "2022-23"
]
VAL_SEASONS = [
    "2023-24",
    "2024-25"
]
TEST_SEASON = "2025-26"
CURRENT_SEASON = "2026-27"

# --- Elo ---
ELO_START = 1500              # rating of every team at the start of the first season
ELO_K = 20                    # how much one game moves the ratings
ELO_HOME_ADV = 100            # rating points added to the home team when computing the win probability
ELO_USE_MARGIN = True         # a bigger win moves the ratings more (False: every win counts the same)
ELO_SEASON_REGRESSION = 0.25  # share of the distance to ELO_START that every rating is pulled back before a new season

# --- Rolling features ---
ROLLING_WINDOWS = [5, 10, 20]
H2H_SEASONS = 2               # head-to-head looks at the current season and the one before
MIN_GAMES_IN_WINDOW = None

# --- Features ---
WARMUP_SEASONS = ["2000-01", "2001-02", "2002-03", "2003-04", "2004-05"]  # left out of features.csv
FEATURE_FILL_REGRESSION = 0.25  # empty windows at a season opener: last season's value, this share pulled to the league average

# --- Evaluation and feature selection ---
# Each season below is validated by a model fitted on every season before it (expanding window, back to
# 2005-06). All of them lie in the training and validation seasons above; the test season is in no fold.
VALIDATION_FOLDS = ["2018-19", "2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25"]
CORRELATION_THRESHOLD = 0.9          # of two columns with a higher absolute correlation, only the first is kept
EARLY_SEASON_GAMES = 10              # a game is "early season" if either team has played fewer games than this
CALIBRATION_BINS = 10                # bins of the calibration table

# --- Simulation ---
N_SIMULATIONS = None