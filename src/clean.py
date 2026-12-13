"""Turn the raw team game logs (two rows per game) into one row per game, one file per season.

For every season it reads data/raw/<kind>_<season>.csv for the kinds games, base, advanced, misc
and scoring, joins them on game and team, pairs the two team rows of each game into home/away
columns, checks the data and writes data/processed/games_<season>.csv.

Usage (from the repo root):
    python -m src.clean
"""
import logging
from pathlib import Path

import pandas as pd

import config
from src.download import TEAM_LOG_KINDS, current_season, load_raw, raw_path, season_label, season_start_year

log = logging.getLogger(__name__)

# box score counts kept for both teams (percentages are dropped, they can be recomputed)
BOX_STATS = ["FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "REB",
             "AST", "STL", "BLK", "TOV", "PF"]

REQUIRED = ["GAME_ID", "GAME_DATE", "TEAM_ID", "TEAM_ABBREVIATION", "MATCHUP", "WL", "MIN", "PTS"] + BOX_STATS

# --- Extra stats from the other downloaded kinds ---

EXTRA_KINDS = ["base", "advanced", "misc", "scoring"]  # four_factors is not used: it repeats advanced
# rebound percentages are missing in 13-32% of the rows until 2016-17 and can be recomputed from the box score
DROPPED_STATS = {"OREB_PCT", "DREB_PCT", "REB_PCT"}


def extra_stats(kind: str) -> list[str]:
    """The columns of a kind that go into the cleaned games. OPP_* is a team's own value of the other team."""
    return [c for c in TEAM_LOG_KINDS[kind]["stats"] if not c.startswith("OPP_") and c not in DROPPED_STATS]


EXTRA_STATS = {kind: extra_stats(kind) for kind in EXTRA_KINDS}
ALL_EXTRA = [c for kind in EXTRA_KINDS for c in EXTRA_STATS[kind]]
MISC_POINTS = ["PTS_OFF_TOV", "PTS_2ND_CHANCE", "PTS_FB", "PTS_PAINT"]

# fouls drawn (PFD) were not tracked before 2005-06: the API returns (almost) only zeros for these seasons
PFD_UNTRACKED_SEASONS = {season_label(year) for year in range(2000, 2005)}

# shortened seasons: games per team
GAMES_PER_TEAM = {"1998-99": 50, "2011-12": 66, "2020-21": 72}
# seasons where games were not played at all
KNOWN_GAME_COUNTS = {
    "2012-13": 1229,  # BOS-IND cancelled after the Boston Marathon bombing
    "2019-20": 1059,  # season suspended (COVID), finished in the bubble with fewer games
}


def season_of(raw: pd.DataFrame) -> pd.Series:
    """SEASON_ID is "2" + start year for the regular season, e.g. "22024" -> "2024-25"."""
    return raw["SEASON_ID"].str[1:].astype(int).map(season_label)


# --- Checks ---

def check_raw(raw: pd.DataFrame) -> list[str]:
    """Problems in the raw team rows. Empty list = all good."""
    problems = []
    extra = [c for c in ALL_EXTRA if c in raw.columns]

    missing = raw[REQUIRED + extra].isna()
    if "PFD" in extra:  # the only column that is allowed to be missing, and only in the untracked seasons
        missing["PFD"] &= ~season_of(raw).isin(PFD_UNTRACKED_SEASONS)
    missing = missing.sum()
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
    # the extra stats: points by type are part of the points, shares are between 0 and 1
    misc = [c for c in MISC_POINTS if c in extra]
    if misc:
        rules["misc points <= PTS"] = raw[misc].le(raw["PTS"], axis=0).all(axis=1)
    shares = [c for c in extra if c.startswith("PCT_")]
    if shares:
        rules["PCT_* between 0 and 1"] = ((raw[shares] >= -1e-6) & (raw[shares] <= 1 + 1e-6)).all(axis=1)
    for rule, ok in rules.items():
        if not ok.all():
            problems.append(f"{(~ok).sum()} rows break {rule}, e.g. game {raw.loc[~ok, 'GAME_ID'].iloc[0]}")

    return problems


def rating_warnings(raw: pd.DataFrame, tolerance: float = 1.5) -> list[str]:
    """OFF_RATING should be about 100 * PTS / POSS. A few rows differ in the source data, so this only warns."""
    if not {"OFF_RATING", "POSS"} <= set(raw.columns):
        return []
    diff = (100 * raw["PTS"] / raw["POSS"] - raw["OFF_RATING"]).abs()
    bad = raw[diff > tolerance]
    if bad.empty:
        return []
    return [f"{len(bad)} team rows where OFF_RATING is more than {tolerance} away from 100 * PTS / POSS, "
            f"e.g. game {bad['GAME_ID'].iloc[0]}"]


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

def merge_kinds(games_raw: pd.DataFrame, extras: dict[str, pd.DataFrame], season: str) -> pd.DataFrame:
    """Add the extra stats of one season to the team rows. Every kind must cover exactly the same team rows."""
    keys = ["GAME_ID", "TEAM_ID"]
    have = set(zip(games_raw["GAME_ID"], games_raw["TEAM_ID"]))

    problems = []
    for kind, df in extras.items():
        if df.duplicated(keys).any():
            problems.append(f"{season} {kind}: duplicate team rows")
        got = set(zip(df["GAME_ID"], df["TEAM_ID"]))
        if got != have:
            problems.append(f"{season} {kind}: {len(have - got)} team rows missing and {len(got - have)} "
                            f"not in the games file")
        absent = [c for c in EXTRA_STATS[kind] if c not in df.columns]
        if absent:
            problems.append(f"{season} {kind}: missing columns {absent}")
    fail_if(problems, "the extra stats")

    merged = games_raw
    for kind, df in extras.items():
        merged = merged.merge(df[keys + EXTRA_STATS[kind]], on=keys, how="left", validate="one_to_one")
    return merged


def blank_untracked(raw: pd.DataFrame) -> pd.DataFrame:
    """Fouls drawn are zeros, not real values, before 2005-06: make them missing."""
    if "PFD" not in raw.columns:
        return raw
    raw = raw.copy()
    untracked = season_of(raw).isin(PFD_UNTRACKED_SEASONS)
    raw["PFD"] = raw["PFD"].mask(untracked).astype("Int64")
    return raw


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
    extra = [c for c in ALL_EXTRA if c in raw.columns]
    stats = BOX_STATS + extra
    keep = ["GAME_ID", "TEAM_ID", "TEAM_ABBREVIATION", "PTS", "MIN"] + stats
    rename = lambda side: {c: f"{side}_{c.lower()}" for c in keep if c != "GAME_ID"}

    home = raw.loc[raw["is_home"], keep + ["SEASON_ID", "GAME_DATE", "neutral_site"]].rename(columns=rename("home"))
    away = raw.loc[~raw["is_home"], keep].rename(columns=rename("away"))
    games = home.merge(away, on="GAME_ID", how="inner", validate="one_to_one")

    games = games.rename(columns={
        "GAME_ID": "game_id", "GAME_DATE": "game_date",
        "home_team_abbreviation": "home_team", "away_team_abbreviation": "away_team",
    })
    games["season"] = season_of(games)
    games = games.drop(columns="SEASON_ID")
    games["home_win"] = (games["home_pts"] > games["away_pts"]).astype(int)
    games["margin"] = games["home_pts"] - games["away_pts"]
    # team minutes are 240 for regulation (+25 per overtime), give or take rounding of player minutes
    minutes = games[["home_min", "away_min"]].max(axis=1)
    games["overtimes"] = ((minutes - 240) / 25).round().clip(lower=0).astype(int)

    first = ["game_id", "season", "game_date", "home_team_id", "away_team_id", "home_team", "away_team",
             "home_pts", "away_pts", "home_win", "margin", "overtimes", "neutral_site"]
    box = [f"{side}_{c.lower()}" for side in ("home", "away") for c in stats]
    return games[first + box].sort_values(["game_date", "game_id"]).reset_index(drop=True)


def cached_seasons(raw_dir: Path = config.DATA_RAW) -> list[str]:
    seasons = [p.stem.removeprefix("games_") for p in raw_dir.glob("games_*.csv")]
    return sorted(seasons, key=season_start_year)


# --- Output: one file per season ---

def processed_path(season: str, processed_dir: Path = config.DATA_PROCESSED) -> Path:
    return processed_dir / f"games_{season}.csv"


def save_games(games: pd.DataFrame, processed_dir: Path = config.DATA_PROCESSED) -> list[Path]:
    """Write data/processed/games_<season>.csv for every season, through a temp file."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for season, season_games in games.groupby("season"):
        path = processed_path(season, processed_dir)
        tmp = path.with_suffix(".csv.tmp")
        season_games.to_csv(tmp, index=False)
        tmp.replace(path)
        paths.append(path)
    return paths


def load_games(seasons: str | list[str] | None = None, processed_dir: Path = config.DATA_PROCESSED) -> pd.DataFrame:
    """Read the cleaned games of one season, a list of seasons, or all of them (default), oldest first.

    game_id stays text and game_date becomes a date.
    """
    if isinstance(seasons, str):
        seasons = [seasons]
    if seasons is None:
        seasons = sorted((p.stem.removeprefix("games_") for p in processed_dir.glob("games_*.csv")),
                         key=season_start_year)
    if not seasons:
        raise FileNotFoundError(f"No cleaned seasons in {processed_dir}, run `python -m src.clean` first")
    frames = [pd.read_csv(processed_path(s, processed_dir), dtype={"game_id": str, "season": str},
                          parse_dates=["game_date"]) for s in seasons]
    return pd.concat(frames, ignore_index=True).sort_values(["game_date", "game_id"]).reset_index(drop=True)


def clean(raw_dir: Path = config.DATA_RAW, processed_dir: Path = config.DATA_PROCESSED) -> pd.DataFrame:
    seasons = cached_seasons(raw_dir)
    if not seasons:
        raise FileNotFoundError(f"No raw seasons in {raw_dir}, run `python -m src.download` first")

    parts = []
    for season in seasons:
        extras = {}
        for kind in EXTRA_KINDS:
            if not raw_path(season, raw_dir, kind).exists():
                raise FileNotFoundError(f"No {kind} data for {season} in {raw_dir}, run `python -m src.download` first")
            extras[kind] = load_raw(season, raw_dir, kind)
        parts.append(merge_kinds(load_raw(season, raw_dir), extras, season))
    raw = blank_untracked(pd.concat(parts, ignore_index=True))
    log.info("Loaded %d team rows from %d seasons (%s to %s)", len(raw), len(seasons), seasons[0], seasons[-1])

    fail_if(check_raw(raw), "raw data")
    for warning in rating_warnings(raw):
        log.warning(warning)
    games = to_games(raw)
    fail_if(check_games(games, config.CURRENT_SEASON or current_season()), "cleaned games")

    paths = save_games(games, processed_dir)
    log.info("Saved %d games in %d files in %s (%d columns)", len(games), len(paths), processed_dir, games.shape[1])
    log.info("Neutral-site games: %d, overtime games: %d, home win rate: %.3f",
             games["neutral_site"].sum(), (games["overtimes"] > 0).sum(), games["home_win"].mean())
    return games


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    clean()


if __name__ == "__main__":
    main()
