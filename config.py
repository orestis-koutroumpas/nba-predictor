"""Central configuration. Keep sections separate to avoid merge conflicts."""
from pathlib import Path

# --- Paths ---
ROOT = Path(__file__).parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_PREDICTIONS = ROOT / "data" / "predictions"
DATA_SIMULATIONS = ROOT / "data" / "simulations"
MODELS_DIR = ROOT / "models"
RUNS_DIR = MODELS_DIR / "runs"                  # one folder per training run, never overwritten
FIGURES_DIR = ROOT / "report" / "figures"

# --- Reproducibility ---
RANDOM_SEED = 42

# --- Logging ---
LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"
LOG_DATE_FORMAT = "%H:%M:%S"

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

# --- Training ---
SEARCH_ITERATIONS = 40               # settings the random search tries per model
SEARCH_ITERATIONS_BY_MODEL = {"random_forest": 15}  # fewer for the slow ones
CALIBRATION_SPLITS = 3               # time-ordered splits of the training rows the calibrator learns from
CALIBRATION_MIN_GAIN = 0.0005        # a calibrated version is kept only if it lowers the mean log loss by more than this
PROBABILITY_CLIP = 1e-3              # calibrated probabilities are kept between this and 1 minus this: log loss is unlimited at exactly 0 or 1
N_JOBS = -1                          # cores used by the search and the fold scoring (-1 = all)

# Selection steps (see src/train.py): RFE driven by a logistic regression, or a small forest's top columns
SELECT_COLUMNS = 30                  # columns a selection step keeps before the search changes it
RFE_STEP = 5                         # columns RFE drops at a time
RFE_MODEL = {"alpha": 20, "max_iter": 2000}
SELECTOR_FOREST = {"n_estimators": 100, "min_samples_leaf": 50, "max_features": "sqrt"}

# The models, and how each one chooses its columns (see src/train.py and src/selection.py):
#   "rfe"     a scaler, then RFE driven by a logistic regression
#   "forest"  no scaler, then the top columns of a small random forest
MODEL_SELECTION = {
    "logreg": "rfe",
    "naive_bayes": "rfe",
    "random_forest": "forest",
    "boosting": "forest",
    "mlp": "rfe",
}

# The scikit-learn class of each model, as "module.ClassName". It must give probabilities (predict_proba).
# To add a model, give it a line here and in MODEL_SELECTION, then its MODEL_SETTINGS and SEARCH_SPACES below.
MODEL_CLASSES = {
    "logreg": "sklearn.linear_model.LogisticRegression",
    "naive_bayes": "sklearn.naive_bayes.GaussianNB",
    "random_forest": "sklearn.ensemble.RandomForestClassifier",
    "boosting": "sklearn.ensemble.HistGradientBoostingClassifier",
    "mlp": "sklearn.neural_network.MLPClassifier",
}

# Starting settings of each model, before the search. Names are the scikit-learn parameter names.
MODEL_SETTINGS = {
    "logreg": {
        "alpha": 20, 
        "max_iter": 2000
        },          # alpha = 1/C
    "naive_bayes": {},
    "random_forest": {
        "n_estimators": 150, 
        "min_samples_leaf": 20, 
        "max_features": "sqrt"
        },
    "boosting": {
        "max_iter": 200, 
        "learning_rate": 0.03, 
        "max_depth": 3, 
        "min_samples_leaf": 100
        },
    "mlp": {
        "hidden_layer_sizes": (32,), 
        "alpha": 1.0, 
        "max_iter": 500, 
        "early_stopping": True
        },
}

# What the random search draws from, per model.
#   a list               one of these values
#   ("log", low, high)   log-uniform between low and high
#   ("int", low, high)   a whole number from low up to high - 1
# "select" is the number of columns the selection step keeps; None means no selection.
SEARCH_SPACES = {
    "logreg": {
        "select": [15, 30, 50, None],
        "alpha": ("log", 1, 1000),                       # C from 0.001 to 1
        "l1_ratio": [0.0, 1.0],                          # L2 or L1
    },
    "naive_bayes": {
        "select": [15, 30, 50, None],
        "var_smoothing": ("log", 1e-9, 1e-1),
    },
    "random_forest": {
        "select": [15, 30, 50, None],
        "min_samples_leaf": ("int", 5, 150),
        "max_features": ["sqrt", 0.2, 0.33, 0.5],
        "max_depth": [None, 8, 12, 16],
    },
    "boosting": {
        "select": [15, 30, 50, None],
        "learning_rate": ("log", 0.01, 0.2),
        "max_iter": ("int", 100, 600),
        "max_depth": [2, 3, 4, 6],
        "min_samples_leaf": ("int", 20, 300),
        "l2_regularization": ("log", 1e-3, 10),
    },
    "mlp": {
        "select": [15, 30, 50, None],
        "hidden_layer_sizes": [(16,), (32,), (64,), (32, 16)],
        "alpha": ("log", 1e-2, 1e2),
        "learning_rate_init": ("log", 1e-4, 1e-2),
    },
}

# --- Simulation ---
N_SIMULATIONS = None