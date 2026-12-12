"""Turn the raw team game logs (two rows per game) into one row per game.

Reads every data/raw/games_<season>.csv, pairs the two team rows of each game into
home/away columns, checks the data and writes data/processed/games.csv.

Usage (from the repo root):
    python -m src.clean
"""
import logging
from pathlib import Path

import pandas as pd

import config
from src.download import current_season, load_raw, season_label, season_start_year

log = logging.getLogger(__name__)

# box score counts kept for both teams (percentages are dropped, they can be recomputed)
BOX_STATS = ["FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "REB",
             "AST", "STL", "BLK", "TOV", "PF"]

REQUIRED = ["GAME_ID", "GAME_DATE", "TEAM_ID", "TEAM_ABBREVIATION", "MATCHUP", "WL", "MIN", "PTS"] + BOX_STATS

# shortened seasons: games per team
GAMES_PER_TEAM = {"1998-99": 50, "2011-12": 66, "2020-21": 72}
# seasons where games were not played at all
KNOWN_GAME_COUNTS = {
    "2012-13": 1229,  # BOS-IND cancelled after the Boston Marathon bombing
    "2019-20": 1059,  # season suspended (COVID), finished in the bubble with fewer games
}

OUTPUT = config.DATA_PROCESSED / "games.csv"


# --- Checks ---

def check_raw(raw: pd.DataFrame) -> list[str]:
    """Problems in the raw team rows. Empty list = all good."""
    problems = []

    missing = raw[REQUIRED].isna().sum()
    for col, n in missing[missing > 0].items():
        problems.append(f"{n} missing values in {col}")

    dup = raw.duplicated(["GAME_ID", "TEAM_ID"])
    if dup.any():
        problems.append(f"duplicate team rows in games {sorted(raw.loc[dup, 'GAME_ID'].unique())[:5]}")

    g = raw.groupby("GAME_ID")
    rows = g.size()
    if (rows != 2).any():
        problems.append(f"games without exactly 2 rows: {list(rows[rows != 2].index[:5])}")

    results = g["WL"].agg(lambda s: "".join(sorted(s)))
    if (results[rows == 2] != "LW").any():
        problems.append(f"games without one W and one L: {list(results[(rows == 2) & (results != 'LW')].index[:5])}")

    dates = g["GAME_DATE"].nunique()
    if (dates > 1).any():
        problems.append(f"games with two different dates: {list(dates[dates > 1].index[:5])}")

    # box score consistency within each team row
    rules = {
        "PTS == 2*FGM + FG3M + FTM": raw["PTS"] == 2 * raw["FGM"] + raw["FG3M"] + raw["FTM"],
        "REB == OREB + DREB": raw["REB"] == raw["OREB"] + raw["DREB"],
        "FGM <= FGA": raw["FGM"] <= raw["FGA"],
        "FG3M <= FG3A": raw["FG3M"] <= raw["FG3A"],
        "FG3M <= FGM": raw["FG3M"] <= raw["FGM"],
        "FTM <= FTA": raw["FTM"] <= raw["FTA"],
    }
    for rule, ok in rules.items():
        if not ok.all():
            problems.append(f"{(~ok).sum()} rows break {rule}, e.g. game {raw.loc[~ok, 'GAME_ID'].iloc[0]}")

    return problems


def expected_games(season: str, n_teams: int) -> int:
    if season in KNOWN_GAME_COUNTS:
        return KNOWN_GAME_COUNTS[season]
    return n_teams * GAMES_PER_TEAM.get(season, 82) // 2


def check_games(games: pd.DataFrame, current: str) -> list[str]:
    """Problems in the cleaned one-row-per-game table."""
    problems = []

    if games["game_id"].duplicated().any():
        problems.append("duplicate game ids after cleaning")
    if (games["home_team_id"] == games["away_team_id"]).any():
        problems.append("games where a team plays itself")

    tie = games["home_pts"] == games["away_pts"]
    wrong = games["home_win"] != (games["home_pts"] > games["away_pts"]).astype(int)
    if (tie | wrong).any():
        problems.append(f"W/L does not match the score in games {list(games.loc[tie | wrong, 'game_id'][:5])}")

    for season, s in games.groupby("season"):
        teams = pd.concat([s["home_team_id"], s["away_team_id"]]).nunique()
        expected = expected_games(season, teams)
        if season == current:
            if len(s) > expected:
                problems.append(f"{season}: {len(s)} games, more than a full season ({expected})")
        elif len(s) != expected:
            problems.append(f"{season}: {len(s)} games, expected {expected} ({teams} teams)")

    return problems


def fail_if(problems: list[str], what: str) -> None:
    if problems:
        msg = f"{len(problems)} problem(s) in {what}:\n  - " + "\n  - ".join(problems)
        raise ValueError(msg)


# --- Cleaning ---

def mark_home(raw: pd.DataFrame) -> pd.DataFrame:
    """Add is_home and neutral_site.

    MATCHUP is "BOS vs. NYK" on the home team's row and "NYK @ BOS" on the away team's row.
    Neutral-site games (international games, NBA Cup semifinals) have the same "X @ Y" on both
    rows; there Y is the designated home team.
    """
    raw = raw.copy()
    has_vs = raw["MATCHUP"].str.contains(" vs. ", regex=False)
    after_at = raw["MATCHUP"].str.split(" @ ", regex=False).str[1]
    raw["is_home"] = has_vs | (after_at == raw["TEAM_ABBREVIATION"])
    raw["neutral_site"] = (~raw.groupby("GAME_ID")["MATCHUP"].transform(
        lambda m: m.str.contains(" vs. ", regex=False).any())).astype(int)

    homes = raw.groupby("GAME_ID")["is_home"].sum()
    if (homes != 1).any():
        raise ValueError(f"cannot tell the home team in games {list(homes[homes != 1].index[:5])}")
    return raw


def to_games(raw: pd.DataFrame) -> pd.DataFrame:
    """Pair the two team rows of every game into one row with home_* and away_* columns."""
    raw = mark_home(raw)
    keep = ["GAME_ID", "TEAM_ID", "TEAM_ABBREVIATION", "PTS", "MIN"] + BOX_STATS
    rename = lambda side: {c: f"{side}_{c.lower()}" for c in keep if c != "GAME_ID"}

    home = raw.loc[raw["is_home"], keep + ["SEASON_ID", "GAME_DATE", "neutral_site"]].rename(columns=rename("home"))
    away = raw.loc[~raw["is_home"], keep].rename(columns=rename("away"))
    games = home.merge(away, on="GAME_ID", how="inner", validate="one_to_one")

    games = games.rename(columns={
        "GAME_ID": "game_id", "GAME_DATE": "game_date",
        "home_team_abbreviation": "home_team", "away_team_abbreviation": "away_team",
    })
    # SEASON_ID is "2" + start year for the regular season, e.g. "22024" -> "2024-25"
    games["season"] = games.pop("SEASON_ID").str[1:].astype(int).map(season_label)
    games["home_win"] = (games["home_pts"] > games["away_pts"]).astype(int)
    games["margin"] = games["home_pts"] - games["away_pts"]
    # team minutes are 240 for regulation (+25 per overtime), give or take rounding of player minutes
    minutes = games[["home_min", "away_min"]].max(axis=1)
    games["overtimes"] = ((minutes - 240) / 25).round().clip(lower=0).astype(int)

    first = ["game_id", "season", "game_date", "home_team_id", "away_team_id", "home_team", "away_team",
             "home_pts", "away_pts", "home_win", "margin", "overtimes", "neutral_site"]
    box = [f"{side}_{c.lower()}" for side in ("home", "away") for c in BOX_STATS]
    return games[first + box].sort_values(["game_date", "game_id"]).reset_index(drop=True)


def cached_seasons(raw_dir: Path = config.DATA_RAW) -> list[str]:
    seasons = [p.stem.removeprefix("games_") for p in raw_dir.glob("games_*.csv")]
    return sorted(seasons, key=season_start_year)


def clean(raw_dir: Path = config.DATA_RAW, output: Path = OUTPUT) -> pd.DataFrame:
    seasons = cached_seasons(raw_dir)
    if not seasons:
        raise FileNotFoundError(f"No raw seasons in {raw_dir}, run `python -m src.download` first")
    raw = pd.concat([load_raw(s, raw_dir) for s in seasons], ignore_index=True)
    log.info("Loaded %d team rows from %d seasons (%s to %s)", len(raw), len(seasons), seasons[0], seasons[-1])

    fail_if(check_raw(raw), "raw data")
    games = to_games(raw)
    fail_if(check_games(games, config.CURRENT_SEASON or current_season()), "cleaned games")

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".csv.tmp")
    games.to_csv(tmp, index=False)
    tmp.replace(output)

    log.info("Saved %d games to %s", len(games), output)
    log.info("Neutral-site games: %d, overtime games: %d, home win rate: %.3f",
             games["neutral_site"].sum(), (games["overtimes"] > 0).sum(), games["home_win"].mean())
    return games


def load_games(path: Path = OUTPUT) -> pd.DataFrame:
    """Read the cleaned games table (game_id stays text, game_date becomes a date)."""
    return pd.read_csv(path, dtype={"game_id": str, "season": str}, parse_dates=["game_date"])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    clean()


if __name__ == "__main__":
    main()
