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

# --- Season splits (TODO: fill in) ---
TRAIN_SEASONS = []
VAL_SEASONS = []
TEST_SEASON = None
CURRENT_SEASON = None

# --- Elo ---
ELO_K = None
ELO_HOME_ADV = None
ELO_SEASON_REGRESSION = None

# --- Rolling features ---
ROLLING_WINDOWS = [5, 10, 20]
MIN_GAMES_IN_WINDOW = None

# --- Simulation ---
N_SIMULATIONS = None