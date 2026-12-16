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

# --- Season splits (TODO: fill in) ---
TRAIN_SEASONS = []
VAL_SEASONS = []
TEST_SEASON = None
CURRENT_SEASON = None

# --- Elo ---
ELO_START = 1500              # rating of every team at the start of the first season
ELO_K = 20                    # how much one game moves the ratings
ELO_HOME_ADV = 100            # rating points added to the home team when computing the win probability
ELO_USE_MARGIN = True         # a bigger win moves the ratings more (False: every win counts the same)
ELO_SEASON_REGRESSION = 0.25  # share of the distance to ELO_START that every rating is pulled back before a new season

# --- Rolling features ---
ROLLING_WINDOWS = [5, 10, 20]
MIN_GAMES_IN_WINDOW = None

# --- Features ---
WARMUP_SEASONS = ["2000-01", "2001-02", "2002-03", "2003-04", "2004-05"]  # left out of features.csv
FEATURE_FILL_REGRESSION = 0.25  # empty windows at a season opener: last season's value, this share pulled to the league average

# --- Simulation ---
N_SIMULATIONS = None