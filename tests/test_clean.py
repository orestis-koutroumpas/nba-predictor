import numpy as np
import pandas as pd
import pytest

import config
from src import clean as cl
from src import download as dl


def team_row(game_id, team_id, abbr, matchup, wl, pts, minutes=240, date="2024-11-01"):
    """One raw team row. Points are all from 2-pointers and free throws so the box score adds up."""
    ftm = pts % 2
    return {
        "SEASON_ID": "22024", "TEAM_ID": team_id, "TEAM_ABBREVIATION": abbr, "GAME_ID": game_id,
        "GAME_DATE": pd.Timestamp(date), "MATCHUP": matchup, "WL": wl, "MIN": minutes, "PTS": pts,
        "FGM": (pts - ftm) // 2, "FGA": 90, "FG3M": 0, "FG3A": 30, "FTM": ftm, "FTA": 20,
        "OREB": 10, "DREB": 30, "REB": 40, "AST": 25, "STL": 7, "BLK": 5, "TOV": 14, "PF": 20,
    }


def normal_game():
    # BOS at home beats NYK 110-100
    return [team_row("0022400001", 1, "BOS", "BOS vs. NYK", "W", 110),
            team_row("0022400001", 2, "NYK", "NYK @ BOS", "L", 100)]


def neutral_game():
    # played in Paris, both rows say "IND @ SAS": SAS is the designated home team, IND wins in overtime
    return [team_row("0022400002", 3, "IND", "IND @ SAS", "W", 136, minutes=266),
            team_row("0022400002", 4, "SAS", "IND @ SAS", "L", 98, minutes=265)]


def raw(*games):
    return pd.DataFrame([row for game in games for row in game])


def test_normal_game_becomes_one_row():
    g = cl.to_games(raw(normal_game())).iloc[0]
    assert (g.home_team, g.away_team) == ("BOS", "NYK")
    assert (g.home_pts, g.away_pts, g.home_win, g.margin) == (110, 100, 1, 10)
    assert g.neutral_site == 0 and g.overtimes == 0
    assert g.season == "2024-25"


def test_neutral_site_game():
    g = cl.to_games(raw(neutral_game())).iloc[0]
    assert (g.home_team, g.away_team) == ("SAS", "IND")
    assert g.neutral_site == 1
    assert g.home_win == 0 and g.margin == -38
    assert g.overtimes == 1


def test_output_columns():
    games = cl.to_games(raw(normal_game(), neutral_game()))
    assert len(games) == 2
    assert games.columns[:13].tolist() == ["game_id", "season", "game_date", "home_team_id", "away_team_id",
                                           "home_team", "away_team", "home_pts", "away_pts", "home_win",
                                           "margin", "overtimes", "neutral_site"]
    assert "home_fga" in games and "away_tov" in games
    assert games.isna().sum().sum() == 0


def test_good_raw_data_has_no_problems():
    assert cl.check_raw(raw(normal_game(), neutral_game())) == []


@pytest.mark.parametrize("break_it, message", [
    (lambda r: pd.concat([r, r.iloc[[0]].assign(TEAM_ID=9)]), "exactly 2 rows"),
    (lambda r: r.assign(WL="W"), "one W and one L"),
    (lambda r: r.assign(PTS=r.PTS + 1), "PTS == 2*FGM + FG3M + FTM"),
    (lambda r: r.assign(REB=0), "REB == OREB + DREB"),
    (lambda r: r.assign(PTS=None), "missing values in PTS"),
    (lambda r: pd.concat([r, r.iloc[[0]]]), "duplicate team rows"),
])
def test_broken_raw_data_is_caught(break_it, message):
    problems = cl.check_raw(break_it(raw(normal_game())))
    assert any(message in p for p in problems), problems


def test_unclear_home_team_fails():
    both_vs = raw(normal_game()).assign(MATCHUP="BOS vs. NYK")
    with pytest.raises(ValueError, match="home team"):
        cl.to_games(both_vs)


def test_expected_games():
    assert cl.expected_games("2024-25", 30) == 1230
    assert cl.expected_games("2002-03", 29) == 1189
    assert cl.expected_games("2011-12", 30) == 990
    assert cl.expected_games("2012-13", 30) == 1229


def test_game_count_check_skips_current_season():
    games = cl.to_games(raw(normal_game()))
    assert any("expected" in p for p in cl.check_games(games, current="2026-27"))
    assert cl.check_games(games, current="2024-25") == []


# --- extra stats (advanced, misc, scoring, base) ---

def with_extras(df, season_id="22024"):
    """Add the extra stats to raw team rows, with values that pass the checks."""
    df = df.assign(SEASON_ID=season_id)
    for c in cl.ALL_EXTRA:
        df[c] = 0.5
    df["BLKA"] = 5
    df["PFD"] = 20 + df["TEAM_ID"]
    df["POSS"] = 100
    df["OFF_RATING"] = df["PTS"].astype(float)  # 100 * PTS / POSS
    df["DEF_RATING"] = 100.0
    df["NET_RATING"] = df["OFF_RATING"] - 100.0
    for c in cl.MISC_POINTS:
        df[c] = 10
    return df


def kind_frames(raw_df):
    """The separate raw files of the extra kinds, as downloaded."""
    return {kind: raw_df[["GAME_ID", "TEAM_ID"] + cl.EXTRA_STATS[kind]].copy() for kind in cl.EXTRA_KINDS}


def test_extra_columns_are_chosen_as_planned():
    assert len(cl.ALL_EXTRA) == 33 == len(set(cl.ALL_EXTRA))
    assert not set(cl.ALL_EXTRA) & set(dl.EXPECTED_COLUMNS)  # nothing is added twice
    assert not any(c.startswith("OPP_") or c in cl.DROPPED_STATS for c in cl.ALL_EXTRA)
    assert {"POSS", "OFF_RATING", "PTS_FB", "PCT_FGA_3PT", "BLKA", "PFD"} <= set(cl.ALL_EXTRA)


def test_extra_stats_become_home_and_away_columns():
    games = cl.to_games(with_extras(raw(normal_game())))
    g = games.iloc[0]
    assert (g.home_poss, g.away_poss) == (100, 100)
    assert (g.home_off_rating, g.away_off_rating) == (110, 100)
    assert (g.home_pfd, g.away_pfd) == (21, 22)  # BOS is team 1, NYK is team 2
    assert "home_opp_pts_fb" not in games and "home_oreb_pct" not in games
    assert games.shape[1] == 13 + 2 * (len(cl.BOX_STATS) + len(cl.ALL_EXTRA))
    assert games.isna().sum().sum() == 0


def test_merge_adds_the_extra_columns():
    games_raw = with_extras(raw(normal_game(), neutral_game()))[list(raw(normal_game()).columns)]
    merged = cl.merge_kinds(games_raw, kind_frames(with_extras(games_raw)), "2024-25")
    assert len(merged) == len(games_raw)
    assert set(cl.ALL_EXTRA) <= set(merged.columns)


@pytest.mark.parametrize("break_it, message", [
    (lambda d: d.iloc[:-1], "1 team rows missing"),
    (lambda d: pd.concat([d, d.iloc[[0]].assign(TEAM_ID=99)]), "1 not in the games file"),
    (lambda d: pd.concat([d, d.iloc[[0]]]), "duplicate team rows"),
    (lambda d: d.drop(columns="POSS"), "missing columns"),
])
def test_merge_fails_when_kinds_do_not_match(break_it, message):
    games_raw = raw(normal_game())
    extras = kind_frames(with_extras(games_raw))
    extras["advanced"] = break_it(extras["advanced"])
    with pytest.raises(ValueError, match=message):
        cl.merge_kinds(games_raw, extras, "2024-25")


def test_untracked_fouls_drawn_become_missing():
    early = with_extras(raw(normal_game()), season_id="22002")   # 2002-03
    late = with_extras(raw(normal_game()), season_id="22005")    # 2005-06

    assert cl.blank_untracked(early)["PFD"].isna().all()
    assert cl.blank_untracked(late)["PFD"].notna().all()
    assert cl.check_raw(cl.blank_untracked(early)) == []
    assert cl.check_raw(cl.blank_untracked(late)) == []


def test_other_missing_values_still_fail():
    late = with_extras(raw(normal_game()), season_id="22005")
    assert any("missing values in PFD" in p for p in cl.check_raw(late.assign(PFD=np.nan)))
    assert any("missing values in POSS" in p for p in cl.check_raw(late.assign(POSS=np.nan)))
    assert any("missing values in POSS" in p
               for p in cl.check_raw(cl.blank_untracked(with_extras(raw(normal_game()), season_id="22002").assign(POSS=np.nan))))


@pytest.mark.parametrize("break_it, message", [
    (lambda d: d.assign(PTS_PAINT=500), "misc points <= PTS"),
    (lambda d: d.assign(PCT_FGA_2PT=1.5), "PCT_* between 0 and 1"),
    (lambda d: d.assign(PCT_AST_FGM=-0.2), "PCT_* between 0 and 1"),
])
def test_extra_stat_rules_are_checked(break_it, message):
    problems = cl.check_raw(break_it(with_extras(raw(normal_game()))))
    assert any(message in p for p in problems), problems


def test_rating_warning_for_inconsistent_off_rating():
    good = with_extras(raw(normal_game()))
    assert cl.rating_warnings(good) == []
    assert len(cl.rating_warnings(good.assign(OFF_RATING=150.0))) == 1
    assert cl.rating_warnings(raw(normal_game())) == []  # no extra stats, nothing to compare


def test_clean_writes_one_file_per_season(tmp_path, monkeypatch):
    monkeypatch.setattr(cl, "expected_games", lambda season, n_teams: 2)  # two fake games per season
    monkeypatch.setattr(config, "CURRENT_SEASON", "2024-25")
    raw_dir, processed_dir = tmp_path / "raw", tmp_path / "processed"

    for season, season_id, date, ids in [("2023-24", "22023", "2023-11-01", ("0022300001", "0022300002")),
                                         ("2024-25", "22024", "2024-11-01", ("0022400001", "0022400002"))]:
        rows = raw([team_row(ids[0], 1, "BOS", "BOS vs. NYK", "W", 110, date=date),
                    team_row(ids[0], 2, "NYK", "NYK @ BOS", "L", 100, date=date)],
                   [team_row(ids[1], 3, "IND", "IND @ SAS", "W", 136, minutes=266, date=date),
                    team_row(ids[1], 4, "SAS", "IND @ SAS", "L", 98, minutes=265, date=date)])
        rows = with_extras(rows, season_id)
        dl.save_raw(rows[list(raw(normal_game()).columns)], season, raw_dir)
        for kind, df in kind_frames(rows).items():
            dl.save_raw(df, season, raw_dir, kind)

    cl.clean(raw_dir, processed_dir)

    assert sorted(p.name for p in processed_dir.glob("*")) == ["games_2023-24.csv", "games_2024-25.csv"]
    one = cl.load_games("2024-25", processed_dir)
    assert len(one) == 2 and one["game_id"].is_unique and (one["season"] == "2024-25").all()
    assert one["game_id"].iloc[0] == "0022400001" and "home_poss" in one and "away_pct_fga_3pt" in one

    everything = cl.load_games(processed_dir=processed_dir)
    assert len(everything) == 4 and everything["game_id"].is_unique
    assert everything["game_date"].is_monotonic_increasing
    assert list(cl.load_games(["2023-24", "2024-25"], processed_dir).columns) == list(everything.columns)


def test_clean_asks_for_the_missing_downloads(tmp_path):
    dl.save_raw(with_extras(raw(normal_game()))[list(raw(normal_game()).columns)], "2024-25", tmp_path)
    with pytest.raises(FileNotFoundError, match="base data for 2024-25"):
        cl.clean(tmp_path, tmp_path / "out")
