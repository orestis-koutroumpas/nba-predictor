"""Elo ratings of the teams before every game.

Adds two columns to a season file in data/processed: home_elo and away_elo, the ratings of the
two teams *before* the game is played, so a game's own result never leaks into its own columns.

Every team starts at 1500. The games are taken in chronological order (game_date, then game_id).
For each game:

    home win probability = 1 / (1 + 10 ** (-(R_home + 100 - R_away) / 400))

and after the game the winner takes rating points from the loser:

    R_home += K * (home_win - probability)
    R_away -= K * (home_win - probability)

Between two seasons every rating is pulled a quarter of the way back to 1500 (ELO_SEASON_REGRESSION):

    R_start = 1500 + (1 - 0.25) * (R_end - 1500)

A team with no rating yet (its team_id appears for the first time) starts at 1500. A team that is
missing for a season keeps its rating and is pulled back again for every season it is missing.

Usage (from the repo root):
    python -m src.elo                   # all seasons, from the first one
    python -m src.elo --last 2001-02    # up to and including this season
"""
import argparse
import logging
from pathlib import Path

import pandas as pd

import config
from src.clean import load_games, save_games
from src.download import season_range, season_start_year

log = logging.getLogger(__name__)

ELO_COLUMNS = ["home_elo", "away_elo"]


class EloState:
    """The current rating of every team. The same object can later drive the season simulation."""

    def __init__(self, start: float | None = None, k: float | None = None, home_adv: float | None = None,
                 regression: float | None = None):
        self.start = config.ELO_START if start is None else start
        self.k = config.ELO_K if k is None else k
        self.home_adv = config.ELO_HOME_ADV if home_adv is None else home_adv
        self.regression = config.ELO_SEASON_REGRESSION if regression is None else regression
        self.ratings: dict[int, float] = {}

    def rating(self, team_id: int) -> float:
        return self.ratings.get(team_id, self.start)

    def home_win_probability(self, home_id: int, away_id: int) -> float:
        diff = self.rating(home_id) + self.home_adv - self.rating(away_id)
        return 1 / (1 + 10 ** (-diff / 400))

    def update(self, home_id: int, away_id: int, home_win: int) -> None:
        """Move the ratings after a game. What one team gains the other loses."""
        change = self.k * (home_win - self.home_win_probability(home_id, away_id))
        self.ratings[home_id] = self.rating(home_id) + change
        self.ratings[away_id] = self.rating(away_id) - change

    def new_season(self) -> None:
        """Pull every rating back towards the start rating before a new season begins."""
        for team_id, rating in self.ratings.items():
            self.ratings[team_id] = self.start + (1 - self.regression) * (rating - self.start)


def add_elo(games: pd.DataFrame, state: EloState | None = None) -> pd.DataFrame:
    """Return the games with home_elo and away_elo (the ratings before each game).

    The state is updated in place, so after the call it holds the ratings after the last game.
    """
    state = state if state is not None else EloState()
    order = games.sort_values(["game_date", "game_id"]).index

    home_elo, away_elo = {}, {}
    for i, home, away, home_win in zip(order, games.loc[order, "home_team_id"],
                                       games.loc[order, "away_team_id"], games.loc[order, "home_win"]):
        home_elo[i], away_elo[i] = state.rating(home), state.rating(away)  # before the game
        state.update(home, away, home_win)

    games = games.drop(columns=ELO_COLUMNS, errors="ignore").copy()  # copy: one block of columns, no pandas warning
    games["home_elo"] = pd.Series(home_elo)
    games["away_elo"] = pd.Series(away_elo)
    return games


def cleaned_seasons(processed_dir: Path = config.DATA_PROCESSED) -> list[str]:
    seasons = [p.stem.removeprefix("games_") for p in processed_dir.glob("games_*.csv")]
    if not seasons:
        raise FileNotFoundError(f"No cleaned seasons in {processed_dir}, run `python -m src.clean` first")
    seasons = sorted(seasons, key=season_start_year)
    missing = set(season_range(seasons[0], seasons[-1])) - set(seasons)
    if missing:
        raise ValueError(f"Cleaned seasons are missing in {processed_dir}: {sorted(missing)}")
    return seasons


def elo_seasons(last: str | None = None, processed_dir: Path = config.DATA_PROCESSED) -> tuple[pd.DataFrame, EloState]:
    """Calculate the Elo columns from the first season up to `last` and write them into the season files."""
    seasons = cleaned_seasons(processed_dir)
    if last is not None:
        if last not in seasons:
            raise ValueError(f"Season {last} is not in {processed_dir}, choose from {seasons[0]} to {seasons[-1]}")
        seasons = seasons[:seasons.index(last) + 1]

    state = EloState()
    parts = []
    for i, season in enumerate(seasons):
        if i > 0:
            state.new_season()
        start = list(state.ratings.values())
        parts.append(add_elo(load_games(season, processed_dir), state))
        end = list(state.ratings.values())
        log.info("%s: %d games, ratings at the start %s, at the end %.0f to %.0f", season, len(parts[-1]),
                 f"{min(start):.0f} to {max(start):.0f}" if start else "all 1500", min(end), max(end))

    games = pd.concat(parts, ignore_index=True)
    save_games(games, processed_dir)
    return games, state


def main() -> None:
    parser = argparse.ArgumentParser(description="Add home_elo and away_elo to the season files in data/processed.")
    parser.add_argument("--last", default=None, help="last season to calculate, e.g. 2001-02 (default: all)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    elo_seasons(args.last)


if __name__ == "__main__":
    main()
