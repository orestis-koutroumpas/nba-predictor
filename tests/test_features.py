import pandas as pd
import pytest

import config
from src import clean, elo, features, rolling

BOS, NYK, MIA, NEW = 1, 2, 3, 4


def game(gid, date, season, home, away, home_pts, away_pts, neutral=0):
    """One cleaned game. Shooting is fixed per side, the points drive the result."""
    row = {"game_id": gid, "season": season, "game_date": pd.Timestamp(date),
           "home_team_id": home, "away_team_id": away, "home_pts": home_pts, "away_pts": away_pts,
           "home_win": int(home_pts > away_pts), "margin": home_pts - away_pts,
           "overtimes": 0, "neutral_site": neutral}
    for side, fgm in [("home", 40), ("away", 36)]:
        row.update({f"{side}_fgm": fgm, f"{side}_fga": 88, f"{side}_fg3m": 12, f"{side}_ftm": 18,
                    f"{side}_fta": 22, f"{side}_tov": 13, f"{side}_oreb": 10, f"{side}_dreb": 33,
                    f"{side}_poss": 100})
    return row


def history():
    """A warm-up season, then two seasons. NEW appears first in 2006-07."""
    return pd.DataFrame([
        game("00", "2004-11-01", "2004-05", BOS, NYK, 100, 90),
        game("01", "2005-11-01", "2005-06", BOS, NYK, 110, 100),
        game("02", "2005-11-03", "2005-06", NYK, MIA, 95, 105),
        game("03", "2005-11-05", "2005-06", MIA, BOS, 90, 99),
        game("04", "2005-11-07", "2005-06", BOS, MIA, 120, 101),
        game("05", "2006-11-01", "2006-07", BOS, NEW, 101, 99),
        game("06", "2006-11-03", "2006-07", NYK, BOS, 112, 100, neutral=1),
        game("07", "2006-11-05", "2006-07", NEW, BOS, 97, 108),
    ])


def prepared(games):
    """The games as they are after elo.py and rolling.py."""
    state = elo.EloState()
    parts = []
    for i, season in enumerate(sorted(games["season"].unique())):
        if i:
            state.new_season()
        parts.append(elo.add_elo(games[games["season"] == season], state))
    return rolling.add_rolling(pd.concat(parts))


def table_of(games):
    return features.build_features(games, features.league_averages(games)).set_index("game_id")


def test_no_column_of_the_game_itself_is_a_feature():
    cols = features.feature_columns()
    outcome = ["home_win", "margin", "overtimes"]
    outcome += [f"{s}_{c}" for s in ("home", "away") for c in ("pts", "fgm", "fga", "poss", "efg_pct", "pace")]
    assert not set(cols) & set(outcome)
    assert len(cols) == len(set(cols))
    out = table_of(prepared(history()))
    assert list(out.columns) == features.IDENTITY[1:] + cols + ["home_win"]


def test_changing_a_games_own_result_changes_none_of_its_features():
    games = history()
    changed = games.copy()
    i = games.index[games["game_id"] == "03"][0]
    changed.loc[i, ["home_pts", "away_pts", "home_win", "margin", "home_fgm"]] = [150, 60, 1, 90, 70]

    base, after = table_of(prepared(games)), table_of(prepared(changed))
    cols = features.feature_columns()
    pd.testing.assert_frame_equal(base.loc[["00", "01", "02", "03"], cols], after.loc[["00", "01", "02", "03"], cols])
    assert not base.loc[["04"], cols].equals(after.loc[["04"], cols])  # a later game does see it


def test_league_averages_are_of_the_season_before():
    averages = features.league_averages(history())
    # 2005-06: BOS won 3 of 3, NYK 0 of 2, MIA 1 of 3
    assert averages.loc["2006-07", "win_pct"] == pytest.approx((1 + 0 + 1 / 3) / 3)
    assert averages.loc["2005-06", "win_pct"] == pytest.approx(0.5)  # from 2004-05: BOS 1, NYK 0


def test_season_openers_are_filled_from_last_season_pulled_to_the_league():
    games = prepared(history())
    out = table_of(games)
    league = (1 + 0 + 1 / 3) / 3
    expected = league + 0.75 * (1.0 - league)  # BOS won all of 2005-06

    for window in ["last5", "last10", "last20", "season"]:
        assert out.loc["05", f"home_win_pct_{window}"] == pytest.approx(expected)
        assert out.loc["05", f"away_win_pct_{window}"] == pytest.approx(league)  # NEW has no previous season
    assert out.loc["05", "home_win_pct_prev"] == 1.0                           # prev itself is not changed
    assert out.loc["05", "away_win_pct_prev"] == pytest.approx(league)         # NEW: the league average
    assert out.loc["07", "away_win_pct_season"] == pytest.approx(0.5)          # after games: real values


def test_fill_share_comes_from_config(monkeypatch):
    monkeypatch.setattr(config, "FEATURE_FILL_REGRESSION", 0.0)
    out = table_of(prepared(history()))
    assert out.loc["05", "home_win_pct_season"] == 1.0  # the plain previous value


def test_differences_and_elo_columns():
    games = prepared(history())
    out = table_of(games)
    later = out.loc["06"]
    for c in rolling.team_columns():
        assert later[f"diff_{c}"] == pytest.approx(later[f"home_{c}"] - later[f"away_{c}"], nan_ok=True)
    assert later["elo_diff"] == pytest.approx(later["home_elo"] - later["away_elo"])

    state = elo.EloState()
    for gid, neutral in [("05", False), ("06", True)]:
        row = out.loc[gid]
        state.ratings = {1: row["home_elo"], 2: row["away_elo"]}
        assert row["elo_win_prob"] == pytest.approx(state.home_win_probability(1, 2, neutral=neutral))


def test_one_game_alone_gives_the_same_row():
    games = prepared(history())
    averages = features.league_averages(games)
    full = features.build_features(games, averages)
    for i in games.index:
        one = features.build_features(games.loc[[i]], averages)
        pd.testing.assert_frame_equal(one, full.loc[[i]], check_dtype=False)


def test_a_game_still_to_be_played_has_no_target():
    games = prepared(history())
    out = features.build_features(games.drop(columns="home_win").tail(1), features.league_averages(games))
    assert "home_win" not in out and list(out.columns) == features.IDENTITY + features.feature_columns()


def test_missing_rolling_columns_give_a_clear_error():
    with pytest.raises(ValueError, match="src.rolling"):
        features.build_features(history(), features.league_averages(history()))


def test_dataset_file_without_warm_up_and_without_empty_values(tmp_path):
    games = prepared(history())
    clean.save_games(games, tmp_path)
    built = features.build_dataset(tmp_path)

    saved = features.load_features(processed_dir=tmp_path)
    assert saved["game_id"].tolist() == ["01", "02", "03", "04", "05", "06", "07"]  # 2004-05 is left out
    assert saved["home_win"].tolist() == games[games["season"] != "2004-05"]["home_win"].tolist()
    assert saved[features.feature_columns()].notna().all().all()
    assert len(built) == len(saved)
    assert not list(tmp_path.glob("*.tmp"))
    assert features.load_features("2006-07", tmp_path)["game_id"].tolist() == ["05", "06", "07"]
    with pytest.raises(ValueError, match="Seasons not in"):
        features.load_features("2004-05", tmp_path)
