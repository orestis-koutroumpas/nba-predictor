"""The table the models train on: one row per game, only what was known before it, plus the target.

The season files in data/processed hold both what was known before a game (Elo ratings, rolling
columns) and what happened in it (points, shooting, margin, ...). This step is the gate between
them: the inputs are picked by name, so nothing from the game itself can get in. It calculates
nothing from game history; elo.py and rolling.py have done that.

On top of the picked columns it
  - fills the empty current-season windows at a team's first game of a season with last season's
    value, pulled towards the league average like Elo between seasons:
        fill = league + (1 - FEATURE_FILL_REGRESSION) * (previous - league)
    (a team with no previous season gets the league average, in these windows and in _prev)
  - adds home minus away differences, the Elo gap and the Elo home win probability
  - adds the target home_win
  - leaves out the warm-up seasons (config.WARMUP_SEASONS)

Usage (from the repo root, after clean, elo and rolling):
    python -m src.features
"""
import logging
from pathlib import Path

import pandas as pd

import config
from src import rolling
from src.clean import load_games
from src.elo import win_probability

log = logging.getLogger(__name__)

IDENTITY = ["game_id", "season", "game_date", "home_team_id", "away_team_id"]
TARGET = "home_win"
GAME_COLUMNS = ["neutral_site", "home_elo", "away_elo"]  # taken from the season files as they are
ELO_DERIVED = ["elo_diff", "elo_win_prob"]


def feature_columns() -> list[str]:
    """The model inputs, in order. Training and prediction use exactly this list."""
    return (GAME_COLUMNS + ELO_DERIVED + rolling.H2H_COLUMNS + rolling.rolling_columns()
            + [f"diff_{c}" for c in rolling.team_columns()])


def filled_windows() -> list[str]:
    """The windows of the current season, which are empty at a team's first game."""
    return [w for w in rolling.window_names() if w != "prev"]


def league_averages(games: pd.DataFrame) -> pd.DataFrame:
    """For every season, the average over all teams of each stat in the season before.

    The index is the season that *uses* the averages. It is calculated from the finished season's
    own games, so it does not depend on which teams have already played in the current one.
    """
    work = games.copy().assign(_home_poss=rolling.possessions(games, "home"),
                        _away_poss=rolling.possessions(games, "away"))
    played: dict[tuple[str, int], list[dict]] = {}
    for row in work.to_dict("records"):
        for side, other in [("home", "away"), ("away", "home")]:
            key = (row["season"], row[f"{side}_team_id"])
            played.setdefault(key, []).append(rolling.team_game(row, side, other))

    totals = pd.DataFrame([{"season": season, **rolling.stats_from(rolling.summed(team_games))}
                           for (season, _), team_games in played.items()])
    averages = totals.groupby("season").mean()
    averages.index = [rolling._next_season(s) for s in averages.index]
    return averages


def build_features(games: pd.DataFrame, averages: pd.DataFrame) -> pd.DataFrame:
    """The feature table for the given games: a whole history, or a single game in the simulation.

    `games` needs the identity columns, neutral_site, the Elo columns and the rolling columns.
    `averages` comes from league_averages() on the full history. home_win is added when the games
    have it (a game that is still to be played does not).
    """
    needed = IDENTITY + GAME_COLUMNS + rolling.H2H_COLUMNS + rolling.rolling_columns()
    missing = [c for c in needed if c not in games.columns]
    if missing:
        raise ValueError(f"Columns are missing, run `python -m src.elo` and `python -m src.rolling` first: {missing[:5]}")

    out = games[needed].copy()

    # fill the empty current-season windows from last season, pulled towards the league average
    keep = 1 - config.FEATURE_FILL_REGRESSION
    for stat in rolling.STATS:
        league = out["season"].map(averages[stat])
        for side in ("home", "away"):
            previous = out[f"{side}_{stat}_prev"]
            fill = (league + keep * (previous - league)).fillna(league)
            for window in filled_windows():
                column = f"{side}_{stat}_{window}"
                out[column] = out[column].fillna(fill)
            out[f"{side}_{stat}_prev"] = previous.fillna(league)  # only for a team with no previous season

    elo_diff = out["home_elo"] - out["away_elo"]
    home_bonus = config.ELO_HOME_ADV * (1 - out["neutral_site"])
    extra = {"elo_diff": elo_diff, "elo_win_prob": win_probability(elo_diff + home_bonus)}
    extra.update({f"diff_{c}": out[f"home_{c}"] - out[f"away_{c}"] for c in rolling.team_columns()})
    if TARGET in games.columns:
        extra[TARGET] = games[TARGET]
    out = pd.concat([out, pd.DataFrame(extra, index=out.index)], axis=1)

    return out[IDENTITY + feature_columns() + ([TARGET] if TARGET in games.columns else [])]


def features_path(processed_dir: Path = config.DATA_PROCESSED) -> Path:
    return processed_dir / "features.csv"


def build_dataset(processed_dir: Path = config.DATA_PROCESSED) -> pd.DataFrame:
    """Build features.csv from all season files."""
    games = load_games(processed_dir=processed_dir)
    table = build_features(games, league_averages(games))
    table = table[~table["season"].isin(config.WARMUP_SEASONS)].reset_index(drop=True)

    empty = table[feature_columns()].isna().sum()
    if empty.any():
        raise ValueError(f"Missing values in the features: {empty[empty > 0].head().to_dict()}")

    path = features_path(processed_dir)
    tmp = path.with_suffix(".csv.tmp")
    table.to_csv(tmp, index=False)
    tmp.replace(path)
    log.info("%s: %d games (%s to %s), %d features, %d warm-up games left out", path.name, len(table),
             table["season"].min(), table["season"].max(), len(feature_columns()), len(games) - len(table))
    return table


def load_features(seasons: str | list[str] | None = None, processed_dir: Path = config.DATA_PROCESSED) -> pd.DataFrame:
    """Read features.csv, all seasons or only the given ones, oldest first."""
    path = features_path(processed_dir)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist, run `python -m src.features` first")
    table = pd.read_csv(path, dtype={"game_id": str, "season": str}, parse_dates=["game_date"])
    if seasons is None:
        return table
    seasons = [seasons] if isinstance(seasons, str) else list(seasons)
    unknown = sorted(set(seasons) - set(table["season"]))
    if unknown:
        raise ValueError(f"Seasons not in {path.name}: {unknown}")
    return table[table["season"].isin(seasons)].reset_index(drop=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    build_dataset()


if __name__ == "__main__":
    main()
