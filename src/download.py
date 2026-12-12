"""Download regular season team game logs from stats.nba.com and cache them in data/raw.

One LeagueGameFinder call per season returns every game of that season,
two rows per game (one for each team). Seasons that are already cached are
skipped, except the current one, which is refreshed on every run.

Usage (from the repo root):
    python -m src.download
    python -m src.download --first 2015-16 --last 2024-25
    python -m src.download --force
"""
import argparse
import logging
import time
from datetime import date
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import leaguegamefinder

import config

log = logging.getLogger(__name__)

SEASON_TYPE = "Regular Season"

EXPECTED_COLUMNS = [
    "SEASON_ID", "TEAM_ID", "TEAM_ABBREVIATION", "TEAM_NAME", "GAME_ID", "GAME_DATE",
    "MATCHUP", "WL", "MIN", "PTS", "FGM", "FGA", "FG_PCT", "FG3M", "FG3A", "FG3_PCT",
    "FTM", "FTA", "FT_PCT", "OREB", "DREB", "REB", "AST", "STL", "BLK", "TOV", "PF",
    "PLUS_MINUS",
]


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

def raw_path(season: str, raw_dir: Path = config.DATA_RAW) -> Path:
    return raw_dir / f"games_{season}.csv"


def load_raw(season: str, raw_dir: Path = config.DATA_RAW) -> pd.DataFrame:
    """Read a cached season. IDs stay strings (GAME_ID has leading zeros)."""
    return pd.read_csv(
        raw_path(season, raw_dir),
        dtype={"SEASON_ID": str, "GAME_ID": str, "TEAM_ID": "int64"},
        parse_dates=["GAME_DATE"],
    )


def seasons_to_fetch(seasons: list[str], current: str, raw_dir: Path, force: bool = False) -> list[str]:
    """Seasons that need an API call: missing from the cache, or the current one."""
    if force:
        return list(seasons)
    return [s for s in seasons if s == current or not raw_path(s, raw_dir).exists()]


def save_raw(df: pd.DataFrame, season: str, raw_dir: Path) -> Path:
    """Write to a temp file first, so an interrupted run never leaves a half-written season."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_path(season, raw_dir)
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)
    return path


# --- API ---

def fetch_season(season: str, timeout: int, retries: int, sleep: float) -> pd.DataFrame:
    """All regular season team game logs of one season. Retries with a longer timeout on failure."""
    for attempt in range(1, retries + 1):
        try:
            finder = leaguegamefinder.LeagueGameFinder(
                player_or_team_abbreviation="T",
                season_nullable=season,
                season_type_nullable=SEASON_TYPE,
                league_id_nullable="00",
                timeout=timeout * attempt,
            )
            df = finder.get_data_frames()[0]
            break
        except Exception as e:  # timeouts, connection resets, broken JSON from the API
            if attempt == retries:
                raise RuntimeError(f"{season}: failed after {retries} attempts") from e
            wait = sleep * 2 ** attempt
            log.warning("%s: attempt %d failed (%s), retrying in %.0fs", season, attempt, type(e).__name__, wait)
            time.sleep(wait)

    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise RuntimeError(f"{season}: API response is missing columns {sorted(missing)}")
    df = df[EXPECTED_COLUMNS]
    # the API sorts by date descending; oldest first is easier to read
    return df.sort_values(["GAME_DATE", "GAME_ID", "TEAM_ID"]).reset_index(drop=True)


def summarize(df: pd.DataFrame) -> str:
    games = df["GAME_ID"].nunique()
    note = "" if len(df) == 2 * games else "  <-- not 2 rows per game, check in clean step"
    return f"{len(df)} rows, {games} games, {df['GAME_DATE'].min()} to {df['GAME_DATE'].max()}{note}"


# --- Main ---

def download(first: str, last: str | None = None, force: bool = False,
             raw_dir: Path = config.DATA_RAW, fetch=fetch_season) -> list[str]:
    """Download and cache the seasons first..last. Returns the seasons that were fetched."""
    current = config.CURRENT_SEASON or current_season()
    last = last or current
    seasons = season_range(first, last)
    todo = seasons_to_fetch(seasons, current, raw_dir, force)

    log.info("Seasons %s to %s: %d cached, %d to download", first, last, len(seasons) - len(todo), len(todo))
    fetched = []
    for i, season in enumerate(todo):
        if i > 0:
            time.sleep(config.API_SLEEP_SECONDS)
        df = fetch(season, timeout=config.API_TIMEOUT_SECONDS,
                   retries=config.API_RETRIES, sleep=config.API_SLEEP_SECONDS)
        if df.empty:
            log.warning("%s: no games returned, nothing saved", season)
            continue
        save_raw(df, season, raw_dir)
        fetched.append(season)
        log.info("%s: %s", season, summarize(df))
    return fetched


def main() -> None:
    parser = argparse.ArgumentParser(description="Download NBA regular season game logs into data/raw.")
    parser.add_argument("--first", default=config.DOWNLOAD_FIRST_SEASON, help="first season, e.g. 2000-01")
    parser.add_argument("--last", default=config.DOWNLOAD_LAST_SEASON, help="last season (default: current)")
    parser.add_argument("--force", action="store_true", help="download again even if cached")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    download(args.first, args.last, args.force)


if __name__ == "__main__":
    main()
