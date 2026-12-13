"""Download regular season team game logs from stats.nba.com and cache them in data/raw.

Several kinds of data are downloaded, one API call per season and kind, two rows per
game (one for each team):

    games          LeagueGameFinder: the basic box score        -> games_<season>.csv
    base           TeamGameLogs (Base): blocks against, fouls drawn
    advanced       TeamGameLogs (Advanced): ratings, possessions, pace, ...
    misc           TeamGameLogs (Misc): points off turnovers, fast break, paint, ...
    scoring        TeamGameLogs (Scoring): shares of shots and points by type
    four_factors   TeamGameLogs (Four Factors)                  -> <kind>_<season>.csv

Seasons that are already cached are skipped, except the current one, which is
refreshed on every run.

Usage (from the repo root):
    python -m src.download
    python -m src.download --first 2015-16 --last 2024-25
    python -m src.download --kinds advanced misc
    python -m src.download --force
"""
import argparse
import logging
import time
from datetime import date
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import leaguegamefinder, teamgamelogs

import config

log = logging.getLogger(__name__)

SEASON_TYPE = "Regular Season"

# columns of the "games" kind (LeagueGameFinder)
EXPECTED_COLUMNS = [
    "SEASON_ID", "TEAM_ID", "TEAM_ABBREVIATION", "TEAM_NAME", "GAME_ID", "GAME_DATE",
    "MATCHUP", "WL", "MIN", "PTS", "FGM", "FGA", "FG_PCT", "FG3M", "FG3A", "FG3_PCT",
    "FTM", "FTA", "FT_PCT", "OREB", "DREB", "REB", "AST", "STL", "BLK", "TOV", "PF",
    "PLUS_MINUS",
]

# The other kinds come from TeamGameLogs, with a measure type. Each file keeps the keys
# plus the stat columns below. Everything else the API returns is dropped: rank columns,
# AVAILABLE_FLAG, the estimated E_* columns and what the "games" kind already has.
KEYS = ["GAME_ID", "TEAM_ID"]

TEAM_LOG_KINDS = {
    "base": {
        "measure_type": "Base",
        "stats": ["BLKA", "PFD"],
    },
    "advanced": {
        "measure_type": "Advanced",
        "stats": ["OFF_RATING", "DEF_RATING", "NET_RATING", "PACE", "POSS", "PIE", "TS_PCT", "EFG_PCT",
                  "AST_PCT", "AST_RATIO", "AST_TO", "OREB_PCT", "DREB_PCT", "REB_PCT", "TM_TOV_PCT"],
    },
    "misc": {
        "measure_type": "Misc",
        "stats": ["PTS_OFF_TOV", "PTS_2ND_CHANCE", "PTS_FB", "PTS_PAINT",
                  "OPP_PTS_OFF_TOV", "OPP_PTS_2ND_CHANCE", "OPP_PTS_FB", "OPP_PTS_PAINT"],
    },
    "scoring": {
        "measure_type": "Scoring",
        "stats": ["PCT_FGA_2PT", "PCT_FGA_3PT", "PCT_PTS_2PT", "PCT_PTS_2PT_MR", "PCT_PTS_3PT", "PCT_PTS_FB",
                  "PCT_PTS_FT", "PCT_PTS_OFF_TOV", "PCT_PTS_PAINT", "PCT_AST_2PM", "PCT_UAST_2PM",
                  "PCT_AST_3PM", "PCT_UAST_3PM", "PCT_AST_FGM", "PCT_UAST_FGM"],
    },
    "four_factors": {
        "measure_type": "Four Factors",
        "stats": ["EFG_PCT", "FTA_RATE", "TM_TOV_PCT", "OREB_PCT",
                  "OPP_EFG_PCT", "OPP_FTA_RATE", "OPP_TOV_PCT", "OPP_OREB_PCT"],
    },
}

GAMES_KIND = "games"
ALL_KINDS = [GAMES_KIND, *TEAM_LOG_KINDS]


# --- Season helpers ---

def season_label(start_year: int) -> str:
    """2024 -> '2024-25'"""
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def season_start_year(season: str) -> int:
    """'2024-25' -> 2024"""
    start, end = season.split("-")
    if len(start) != 4 or len(end) != 2 or (int(start) + 1) % 100 != int(end):
        raise ValueError(f"Bad season format: {season!r}, expected e.g. '2024-25'")
    return int(start)


def current_season(today: date | None = None) -> str:
    """The season in progress (or the last one, during the summer).

    The regular season starts in October, so from October on we are in the
    season that starts this year.
    """
    today = today or date.today()
    start = today.year if today.month >= 10 else today.year - 1
    return season_label(start)


def season_range(first: str, last: str) -> list[str]:
    first_year, last_year = season_start_year(first), season_start_year(last)
    if first_year > last_year:
        raise ValueError(f"First season {first} is after last season {last}")
    return [season_label(y) for y in range(first_year, last_year + 1)]


# --- Cache ---

def raw_path(season: str, raw_dir: Path = config.DATA_RAW, kind: str = GAMES_KIND) -> Path:
    return raw_dir / f"{kind}_{season}.csv"


def load_raw(season: str, raw_dir: Path = config.DATA_RAW, kind: str = GAMES_KIND) -> pd.DataFrame:
    """Read a cached season. IDs stay strings (GAME_ID has leading zeros)."""
    if kind == GAMES_KIND:
        return pd.read_csv(
            raw_path(season, raw_dir, kind),
            dtype={"SEASON_ID": str, "GAME_ID": str, "TEAM_ID": "int64"},
            parse_dates=["GAME_DATE"],
        )
    return pd.read_csv(raw_path(season, raw_dir, kind), dtype={"GAME_ID": str, "TEAM_ID": "int64"})


def seasons_to_fetch(seasons: list[str], current: str, raw_dir: Path, force: bool = False,
                     kind: str = GAMES_KIND) -> list[str]:
    """Seasons that need an API call: missing from the cache, or the current one."""
    if force:
        return list(seasons)
    return [s for s in seasons if s == current or not raw_path(s, raw_dir, kind).exists()]


def save_raw(df: pd.DataFrame, season: str, raw_dir: Path, kind: str = GAMES_KIND) -> Path:
    """Write to a temp file first, so an interrupted run never leaves a half-written season."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_path(season, raw_dir, kind)
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)
    return path


# --- API ---

def call_api(season: str, kind: str, timeout: int) -> pd.DataFrame:
    """One API call: all regular season team rows of one season for one kind of data."""
    if kind == GAMES_KIND:
        finder = leaguegamefinder.LeagueGameFinder(
            player_or_team_abbreviation="T",
            season_nullable=season,
            season_type_nullable=SEASON_TYPE,
            league_id_nullable="00",
            timeout=timeout,
        )
    else:
        finder = teamgamelogs.TeamGameLogs(
            season_nullable=season,
            season_type_nullable=SEASON_TYPE,
            league_id_nullable="00",
            measure_type_player_game_logs_nullable=TEAM_LOG_KINDS[kind]["measure_type"],
            timeout=timeout,
        )
    return finder.get_data_frames()[0]


def fetch_season(season: str, timeout: int, retries: int, sleep: float, kind: str = GAMES_KIND) -> pd.DataFrame:
    """All regular season team game logs of one season and kind. Retries with a longer timeout on failure."""
    what = f"{kind} {season}"
    for attempt in range(1, retries + 1):
        try:
            df = call_api(season, kind, timeout * attempt)
            break
        except Exception as e:  # timeouts, connection resets, broken JSON from the API
            if attempt == retries:
                raise RuntimeError(f"{what}: failed after {retries} attempts") from e
            wait = sleep * 2 ** attempt
            log.warning("%s: attempt %d failed (%s), retrying in %.0fs", what, attempt, type(e).__name__, wait)
            time.sleep(wait)

    columns = EXPECTED_COLUMNS if kind == GAMES_KIND else KEYS + TEAM_LOG_KINDS[kind]["stats"]
    missing = set(columns) - set(df.columns)
    if missing:
        raise RuntimeError(f"{what}: API response is missing columns {sorted(missing)}")
    df = df[columns]
    if kind == GAMES_KIND:
        # the API sorts by date descending; oldest first is easier to read
        return df.sort_values(["GAME_DATE", "GAME_ID", "TEAM_ID"]).reset_index(drop=True)
    return df.sort_values(KEYS).reset_index(drop=True)


def summarize(df: pd.DataFrame) -> str:
    games = df["GAME_ID"].nunique()
    note = "" if len(df) == 2 * games else "  <-- not 2 rows per game, check in clean step"
    dates = f", {df['GAME_DATE'].min()} to {df['GAME_DATE'].max()}" if "GAME_DATE" in df else ""
    return f"{len(df)} rows, {games} games{dates}{note}"


def same_games_as_cached(df: pd.DataFrame, season: str, kind: str, raw_dir: Path) -> bool:
    """Warn if a new kind does not cover the same (game, team) rows as the cached games file."""
    games_path = raw_path(season, raw_dir)
    if kind == GAMES_KIND or not games_path.exists():
        return True
    cached = pd.read_csv(games_path, usecols=KEYS, dtype={"GAME_ID": str, "TEAM_ID": "int64"})
    have, got = set(zip(cached["GAME_ID"], cached["TEAM_ID"])), set(zip(df["GAME_ID"], df["TEAM_ID"]))
    if have == got:
        return True
    log.warning("%s %s: %d rows only in the games file, %d rows only in %s",
                kind, season, len(have - got), len(got - have), kind)
    return False


# --- Main ---

def download(first: str, last: str | None = None, force: bool = False,
             raw_dir: Path = config.DATA_RAW, fetch=fetch_season,
             kinds: list[str] | None = None) -> list[tuple[str, str]]:
    """Download and cache the seasons first..last. Returns the (kind, season) pairs that were fetched."""
    kinds = list(kinds or config.DOWNLOAD_KINDS)
    unknown = set(kinds) - set(ALL_KINDS)
    if unknown:
        raise ValueError(f"Unknown kinds {sorted(unknown)}, choose from {ALL_KINDS}")
    kinds = [k for k in ALL_KINDS if k in kinds]  # "games" first, so the other kinds can be checked against it

    current = config.CURRENT_SEASON or current_season()
    last = last or current
    seasons = season_range(first, last)
    todo = [(kind, season) for kind in kinds for season in seasons_to_fetch(seasons, current, raw_dir, force, kind)]

    log.info("Seasons %s to %s, kinds %s: %d of %d files to download",
             first, last, ", ".join(kinds), len(todo), len(seasons) * len(kinds))
    fetched = []
    for i, (kind, season) in enumerate(todo):
        if i > 0:
            time.sleep(config.API_SLEEP_SECONDS)
        df = fetch(season, timeout=config.API_TIMEOUT_SECONDS,
                   retries=config.API_RETRIES, sleep=config.API_SLEEP_SECONDS, kind=kind)
        if df.empty:
            log.warning("%s %s: no games returned, nothing saved", kind, season)
            continue
        same_games_as_cached(df, season, kind, raw_dir)
        save_raw(df, season, raw_dir, kind)
        fetched.append((kind, season))
        log.info("%s %s: %s", kind, season, summarize(df))
    return fetched


def main() -> None:
    parser = argparse.ArgumentParser(description="Download NBA regular season game logs into data/raw.")
    parser.add_argument("--first", default=config.DOWNLOAD_FIRST_SEASON, help="first season, e.g. 2000-01")
    parser.add_argument("--last", default=config.DOWNLOAD_LAST_SEASON, help="last season (default: current)")
    parser.add_argument("--kinds", nargs="+", choices=ALL_KINDS, default=config.DOWNLOAD_KINDS,
                        help="which kinds of data to download (default: all)")
    parser.add_argument("--force", action="store_true", help="download again even if cached")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    download(args.first, args.last, args.force, kinds=args.kinds)


if __name__ == "__main__":
    main()
