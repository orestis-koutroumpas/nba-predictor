"""Rolling stats, form and rest for every team before every game.

For each game and each team we compute, from earlier games of the same season only:
  - the stats over the last N games (N in config.ROLLING_WINDOWS) and over the season so far
  - the same stats over the whole previous season (useful at the start of a season)
  - the current streak of this season: +3 after three wins in a row, -2 after two losses
  - rest: days since the last game, back-to-back flag, games in the last 7 days, games played
For each game we also compute the head-to-head record of the two teams over the current and the
previous season (config.H2H_SEASONS), from the home team's point of view.

A TeamState holds what each team has done so far and is updated game by game. The same object
builds the historical table and can drive the season simulation later, so both use the same code.

Rates are computed from summed counts over the window (e.g. eFG% = sum of made shots / sum of
attempts), not as the average of per-game percentages.

Usage (from the repo root):
    python -m src.rolling
"""
import logging
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.clean import load_games, save_games
from src.elo import cleaned_seasons

log = logging.getLogger(__name__)

# counts kept for every team game, from the team's point of view ("opp_" = the other team)
COUNTS = ["win", "pts", "opp_pts", "poss", "opp_poss", "minutes",
          "fgm", "fga", "fg3m", "ftm", "fta", "tov", "oreb", "dreb",
          "opp_fgm", "opp_fga", "opp_fg3m", "opp_ftm", "opp_tov", "opp_oreb", "opp_dreb"]

# stats computed from the counts of a window
STATS = ["win_pct", "margin", "off_rtg", "def_rtg", "net_rtg", "pace",
         "efg", "opp_efg", "tov_pct", "opp_tov_pct", "orb_pct", "drb_pct", "ft_rate", "opp_ft_rate"]

FORM = ["streak"]  # wins (+) or losses (-) in a row right now, 0 before the first game of a season
SCHEDULE = ["games_played", "rest_days", "back_to_back", "games_last_7"]

REST_CAP = 7  # more than a week off counts as a week (also the value for the first game of a season)

# one set per game (not per team), from the home team's point of view
H2H_COLUMNS = ["h2h_games", "h2h_win_pct", "h2h_margin"]


def window_names(windows: list[int] | None = None) -> list[str]:
    return [f"last{w}" for w in (windows or config.ROLLING_WINDOWS)] + ["season", "prev"]


def team_columns(windows: list[int] | None = None) -> list[str]:
    return [f"{stat}_{w}" for w in window_names(windows) for stat in STATS] + FORM + SCHEDULE


def rolling_columns(windows: list[int] | None = None) -> list[str]:
    return [f"{side}_{c}" for side in ("home", "away") for c in team_columns(windows)]


def stats_from(total: dict) -> dict:
    """Stats from summed counts. Empty window -> NaN."""
    n = total["games"]
    if n == 0:
        return {s: np.nan for s in STATS}
    div = lambda a, b: a / b if b else np.nan
    off = 100 * div(total["pts"], total["poss"])
    dfn = 100 * div(total["opp_pts"], total["opp_poss"])
    return {
        "win_pct": total["win"] / n,
        "margin": (total["pts"] - total["opp_pts"]) / n,
        "off_rtg": off,
        "def_rtg": dfn,
        "net_rtg": off - dfn,
        # possessions per 48 minutes; minutes is the game length (48 + 5 per overtime)
        "pace": div((total["poss"] + total["opp_poss"]) / 2 * 48, total["minutes"]),
        "efg": div(total["fgm"] + 0.5 * total["fg3m"], total["fga"]),
        "opp_efg": div(total["opp_fgm"] + 0.5 * total["opp_fg3m"], total["opp_fga"]),
        "tov_pct": div(total["tov"], total["poss"]),
        "opp_tov_pct": div(total["opp_tov"], total["opp_poss"]),
        "orb_pct": div(total["oreb"], total["oreb"] + total["opp_dreb"]),
        "drb_pct": div(total["dreb"], total["dreb"] + total["opp_oreb"]),
        "ft_rate": div(total["ftm"], total["fga"]),
        "opp_ft_rate": div(total["opp_ftm"], total["opp_fga"]),
    }


def streak(games: list) -> int:
    """The run of equal results at the end of the games: positive for wins, negative for losses."""
    n = 0
    for g in reversed(games):
        if g["win"] != games[-1]["win"]:
            break
        n += 1
    return n if not games or games[-1]["win"] else -n


def summed(games) -> dict:
    total = {c: 0.0 for c in COUNTS}
    total["games"] = 0
    for g in games:
        for c in COUNTS:
            total[c] += g[c]
        total["games"] += 1
    return total


# --- Team state ---

@dataclass
class TeamRecord:
    season: str | None = None
    games: list = field(default_factory=list)    # this season's team games, oldest first
    dates: deque = field(default_factory=deque)  # dates of this season's games (for rest)
    prev: dict = field(default_factory=dict)     # stats over the whole previous season


class TeamState:
    """What every team has done so far. features() before a game, update() after it."""

    def __init__(self, windows: list[int] | None = None, min_games: int | None = None):
        self.windows = windows or config.ROLLING_WINDOWS
        self.min_games = min_games or config.MIN_GAMES_IN_WINDOW or 1
        self.teams: dict[int, TeamRecord] = {}
        self.meetings: dict[frozenset, list] = {}  # pair of teams -> [(season, team_id, its margin)]

    def _record(self, team_id: int, season: str) -> TeamRecord:
        rec = self.teams.setdefault(team_id, TeamRecord())
        if rec.season != season:
            # new season: the finished one becomes "prev"; a team that skipped a season starts empty
            finished = rec.season is not None and _next_season(rec.season) == season
            rec.prev = stats_from(summed(rec.games)) if finished else {}
            rec.season, rec.games, rec.dates = season, [], deque()
        return rec

    def features(self, team_id: int, season: str, date: pd.Timestamp) -> dict:
        rec = self._record(team_id, season)
        out = {}
        for w in self.windows:
            recent = rec.games[-w:]
            values = stats_from(summed(recent)) if len(recent) >= min(self.min_games, w) else stats_from(summed([]))
            out.update({f"{s}_last{w}": v for s, v in values.items()})
        out.update({f"{s}_season": v for s, v in stats_from(summed(rec.games)).items()})
        out.update({f"{s}_prev": rec.prev.get(s, np.nan) for s in STATS})

        out["streak"] = streak(rec.games)
        out["games_played"] = len(rec.games)
        if rec.dates:
            rest = (date - rec.dates[-1]).days
            out["rest_days"] = min(rest, REST_CAP)
            out["back_to_back"] = int(rest == 1)
            out["games_last_7"] = sum(1 for d in rec.dates if (date - d).days <= 7)
        else:
            out.update(rest_days=REST_CAP, back_to_back=0, games_last_7=0)
        return out

    def head_to_head(self, home_id: int, away_id: int, season: str) -> dict:
        """The earlier meetings of two teams in the last H2H_SEASONS seasons, seen from the home team.

        Teams that have not met get an even record: 0 games, win share 0.5, margin 0.
        """
        start = int(season[:4])
        margins = [margin if team == home_id else -margin
                   for played, team, margin in self.meetings.get(frozenset((home_id, away_id)), [])
                   if start - int(played[:4]) < config.H2H_SEASONS]
        n = len(margins)
        return {"h2h_games": n,
                "h2h_win_pct": sum(m > 0 for m in margins) / n if n else 0.5,
                "h2h_margin": sum(margins) / n if n else 0.0}

    def add_meeting(self, home_id: int, away_id: int, season: str, margin: float) -> None:
        """Remember a finished game of two teams. margin: home points minus away points."""
        self.meetings.setdefault(frozenset((home_id, away_id)), []).append((season, home_id, margin))

    def update(self, team_id: int, season: str, date: pd.Timestamp, game: dict) -> None:
        rec = self._record(team_id, season)
        rec.games.append(game)
        rec.dates.append(date)
        while (date - rec.dates[0]).days > 7:  # keep only what rest needs
            rec.dates.popleft()


def _next_season(season: str) -> str:
    start = int(season[:4]) + 1
    return f"{start}-{(start + 1) % 100:02d}"


# --- Games table ---

def possessions(games: pd.DataFrame, side: str) -> pd.Series:
    """The API's possessions if the cleaned data has them, else the usual estimate."""
    if f"{side}_poss" in games:
        return games[f"{side}_poss"]
    return games[f"{side}_fga"] - games[f"{side}_oreb"] + games[f"{side}_tov"] + 0.44 * games[f"{side}_fta"]


def team_game(row, side: str, other: str) -> dict:
    """The counts of one game from one team's point of view."""
    g = {
        "win": row["home_win"] if side == "home" else 1 - row["home_win"],
        "pts": row[f"{side}_pts"], "opp_pts": row[f"{other}_pts"],
        "poss": row[f"_{side}_poss"], "opp_poss": row[f"_{other}_poss"],
        "minutes": 48 + 5 * row["overtimes"],
    }
    for c in ["fgm", "fga", "fg3m", "ftm", "fta", "tov", "oreb", "dreb"]:
        g[c] = row[f"{side}_{c}"]
        if c != "fta":
            g[f"opp_{c}"] = row[f"{other}_{c}"]
    return g


def add_rolling(games: pd.DataFrame, state: TeamState | None = None) -> pd.DataFrame:
    """Return the games with the rolling columns for both teams and the head-to-head columns
    (all values before each game).

    The state is updated in place, so after the call it holds every team's record so far.
    """
    state = state if state is not None else TeamState()
    games = games.drop(columns=rolling_columns() + H2H_COLUMNS, errors="ignore").copy()  # copy: no pandas fragmentation warning
    work = games.assign(_home_poss=possessions(games, "home"), _away_poss=possessions(games, "away"))
    work = work.sort_values(["game_date", "game_id"])

    rows = {}
    for idx, row in zip(work.index, work.to_dict("records")):
        season, date = row["season"], row["game_date"]
        home = state.features(row["home_team_id"], season, date)
        away = state.features(row["away_team_id"], season, date)
        h2h = state.head_to_head(row["home_team_id"], row["away_team_id"], season)
        rows[idx] = {**{f"home_{k}": v for k, v in home.items()}, **{f"away_{k}": v for k, v in away.items()}, **h2h}
        state.update(row["home_team_id"], season, date, team_game(row, "home", "away"))
        state.update(row["away_team_id"], season, date, team_game(row, "away", "home"))
        state.add_meeting(row["home_team_id"], row["away_team_id"], season, row["home_pts"] - row["away_pts"])

    feats = pd.DataFrame.from_dict(rows, orient="index")[rolling_columns(state.windows) + H2H_COLUMNS]
    return pd.concat([games, feats.reindex(games.index)], axis=1)


def rolling_seasons(processed_dir: Path = config.DATA_PROCESSED) -> pd.DataFrame:
    """Calculate the rolling columns for all cleaned seasons and write them into the season files."""
    seasons = cleaned_seasons(processed_dir)
    state = TeamState()  # one state for all seasons, so each season knows the one before
    parts = []
    for season in seasons:
        parts.append(add_rolling(load_games(season, processed_dir), state))
        teams = set(parts[-1]["home_team_id"]) | set(parts[-1]["away_team_id"])
        log.info("%s: %d games, %d teams", season, len(parts[-1]), len(teams))
    games = pd.concat(parts, ignore_index=True)
    save_games(games, processed_dir)
    log.info("%d games, %d seasons: added %d rolling columns", len(games), len(seasons),
             len(rolling_columns() + H2H_COLUMNS))
    return games


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    rolling_seasons()


if __name__ == "__main__":
    main()
