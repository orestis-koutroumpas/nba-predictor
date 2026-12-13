import pandas as pd
import pytest

import config
from src import clean
from src import elo


def game(game_id, date, home, away, home_win, season="2000-01", margin=None, neutral=0):
    if margin is None:
        margin = 10 if home_win else -10
    return {"game_id": game_id, "season": season, "game_date": pd.Timestamp(date),
            "home_team_id": home, "away_team_id": away, "home_win": home_win, "margin": margin, "neutral_site": neutral}


def games(*rows):
    return pd.DataFrame(list(rows))


HOME_EDGE = 1 / (1 + 10 ** (-100 / 400))  # win probability of the home team when both ratings are equal


def test_home_win_probability_follows_the_formula():
    state = elo.EloState()
    assert state.home_win_probability(1, 2) == pytest.approx(HOME_EDGE)
    assert HOME_EDGE == pytest.approx(0.6401, abs=1e-4)

    state.ratings = {1: 1500, 2: 1600}  # a 100 point stronger away team cancels the home edge
    assert state.home_win_probability(1, 2) == pytest.approx(0.5)

    state.ratings = {1: 1700, 2: 1500}
    assert state.home_win_probability(1, 2) == pytest.approx(1 / (1 + 10 ** (-300 / 400)))


def test_ratings_are_taken_from_config(monkeypatch):
    monkeypatch.setattr(config, "ELO_USE_MARGIN", False)
    monkeypatch.setattr(config, "ELO_K", 32)
    monkeypatch.setattr(config, "ELO_HOME_ADV", 0)
    monkeypatch.setattr(config, "ELO_START", 1000)
    state = elo.EloState()
    assert (state.k, state.home_adv, state.rating(7), state.use_margin) == (32, 0, 1000, False)
    assert state.home_win_probability(1, 2) == pytest.approx(0.5)


def test_every_team_starts_at_1500_and_ratings_are_before_the_game():
    out = elo.add_elo(games(game("g1", "2000-10-31", 1, 2, 1), game("g2", "2000-11-01", 1, 3, 0)))

    assert (out.loc[0, "home_elo"], out.loc[0, "away_elo"]) == (1500, 1500)  # first game of both teams
    # team 1 won by 10 at home against an equal team: K * multiplier * (1 - p), and team 2 lost the same
    gain = 20 * (13 ** 0.8 / (7.5 + 0.006 * 100)) * (1 - HOME_EDGE)
    assert out.loc[1, "home_elo"] == pytest.approx(1500 + gain)  # team 1 before its second game
    assert out.loc[1, "away_elo"] == 1500                         # team 3 plays its first game


def test_what_one_team_gains_the_other_loses():
    state = elo.EloState()
    out = elo.add_elo(games(game("g1", "2000-10-31", 1, 2, 1), game("g2", "2000-11-01", 2, 3, 0),
                            game("g3", "2000-11-02", 3, 1, 1)), state)
    assert sum(state.ratings.values()) == pytest.approx(3 * 1500)
    assert out["home_elo"].notna().all() and out["away_elo"].notna().all()


def test_without_the_margin_every_win_counts_the_same(monkeypatch):
    monkeypatch.setattr(config, "ELO_USE_MARGIN", False)
    close, blowout = elo.EloState(), elo.EloState()
    close.update(1, 2, 1, margin=1)
    blowout.update(1, 2, 1, margin=40)
    assert close.ratings == blowout.ratings
    assert close.ratings[1] - 1500 == pytest.approx(20 * (1 - HOME_EDGE))


def test_a_bigger_win_moves_both_ratings_more():
    changes = []
    for margin in [1, 5, 10, 20, 40]:
        state = elo.EloState()
        state.update(1, 2, 1, margin=margin)
        changes.append(state.ratings[1] - 1500)
        assert state.ratings[2] - 1500 == pytest.approx(-changes[-1])  # the loser loses the same amount
    assert changes == sorted(changes) and len(set(changes)) == 5

    away = []
    for margin in [-1, -10, -30]:  # the away team wins by more and more
        state = elo.EloState()
        state.update(1, 2, 0, margin=margin)
        away.append(state.ratings[2] - 1500)
    assert away == sorted(away) and away[0] > 0


def test_the_margin_multiplier_follows_the_formula():
    state = elo.EloState()
    assert state.margin_multiplier(10, 0) == pytest.approx(13 ** 0.8 / 7.5)
    assert state.margin_multiplier(-10, 0) == state.margin_multiplier(10, 0)        # only the size counts
    assert state.margin_multiplier(10, 200) == pytest.approx(13 ** 0.8 / (7.5 + 1.2))
    assert state.margin_multiplier(10, 200) < state.margin_multiplier(10, -200)      # a favourite gains less than an underdog


def test_a_big_favourite_gains_less_than_an_underdog_for_the_same_margin():
    favourite, underdog = elo.EloState(), elo.EloState()
    favourite.ratings = {1: 1700.0, 2: 1300.0}
    underdog.ratings = {1: 1300.0, 2: 1700.0}
    favourite.update(1, 2, 1, margin=15)
    underdog.update(1, 2, 1, margin=15)
    assert underdog.ratings[1] - 1300 > favourite.ratings[1] - 1700 > 0


def test_a_neutral_site_gives_no_home_bonus():
    state = elo.EloState()
    assert state.rating_gap(1, 2) == 100 and state.rating_gap(1, 2, neutral=True) == 0
    assert state.home_win_probability(1, 2, neutral=True) == pytest.approx(0.5)

    home, neutral = elo.EloState(), elo.EloState()
    home.update(1, 2, 1)
    neutral.update(1, 2, 1, neutral=True)
    assert neutral.ratings[1] > home.ratings[1]        # beating an equal team without the bonus is worth more


def test_the_neutral_column_is_used_for_the_game():
    normal = elo.add_elo(games(game("g1", "2000-10-31", 1, 2, 1), game("g2", "2000-11-01", 1, 2, 0)))
    neutral = elo.add_elo(games(game("g1", "2000-10-31", 1, 2, 1, neutral=1), game("g2", "2000-11-01", 1, 2, 0)))
    assert normal.loc[0, "home_elo"] == neutral.loc[0, "home_elo"] == 1500   # the same before the first game
    assert neutral.loc[1, "home_elo"] > normal.loc[1, "home_elo"]            # but not after it


def test_an_upset_moves_the_ratings_more_than_an_expected_win():
    upset, expected = elo.EloState(), elo.EloState()
    upset.ratings, expected.ratings = {1: 1400, 2: 1600}, {1: 1400, 2: 1600}
    upset.update(1, 2, 1)     # the weaker home team wins
    expected.update(1, 2, 0)  # the stronger away team wins
    assert upset.ratings[1] - 1400 > 1400 - expected.ratings[1]


def test_games_are_taken_in_chronological_order_whatever_the_row_order():
    rows = [game("g1", "2000-10-31", 1, 2, 1), game("g2", "2000-11-01", 2, 1, 1), game("g3", "2000-11-01", 3, 1, 0)]
    in_order = elo.add_elo(games(*rows)).set_index("game_id")
    shuffled = elo.add_elo(games(rows[2], rows[0], rows[1])).set_index("game_id")
    pd.testing.assert_frame_equal(in_order.sort_index(), shuffled.sort_index())


def test_a_game_never_affects_its_own_or_earlier_ratings():
    rows = [game(f"g{i}", f"2000-11-{i + 1:02d}", 1 + i % 3, 1 + (i + 1) % 3, i % 2) for i in range(12)]
    base = elo.add_elo(games(*rows))

    flipped_last = [dict(r) for r in rows]
    flipped_last[-1]["home_win"] = 1 - flipped_last[-1]["home_win"]
    pd.testing.assert_frame_equal(base[elo.ELO_COLUMNS], elo.add_elo(games(*flipped_last))[elo.ELO_COLUMNS])  # no rating changes

    flipped_5 = [dict(r) for r in rows]
    flipped_5[5]["home_win"] = 1 - flipped_5[5]["home_win"]
    changed = elo.add_elo(games(*flipped_5))
    pd.testing.assert_frame_equal(base[elo.ELO_COLUMNS].iloc[:6], changed[elo.ELO_COLUMNS].iloc[:6])  # up to game 5 the same
    assert not base[elo.ELO_COLUMNS].iloc[6:].equals(changed[elo.ELO_COLUMNS].iloc[6:])               # later games change


def test_the_other_columns_are_left_alone_and_old_elo_columns_are_replaced():
    original = games(game("g1", "2000-10-31", 1, 2, 1), game("g2", "2000-11-01", 2, 1, 0))
    first = elo.add_elo(original)
    again = elo.add_elo(first)  # calculated twice

    assert list(first.columns) == list(original.columns) + elo.ELO_COLUMNS
    pd.testing.assert_frame_equal(first, again)
    pd.testing.assert_frame_equal(first[original.columns], original)


def test_a_new_season_pulls_every_rating_a_quarter_of_the_way_to_1500():
    state = elo.EloState()
    state.ratings = {1: 1700.0, 2: 1300.0, 3: 1500.0}
    state.new_season()
    assert state.ratings == {1: pytest.approx(1650.0), 2: pytest.approx(1350.0), 3: pytest.approx(1500.0)}
    assert sum(state.ratings.values()) == pytest.approx(3 * 1500)


def test_regression_is_taken_from_config(monkeypatch):
    monkeypatch.setattr(config, "ELO_SEASON_REGRESSION", 0.5)
    state = elo.EloState()
    state.ratings = {1: 1700.0}
    state.new_season()
    assert state.ratings[1] == pytest.approx(1600.0)


def write_seasons(processed_dir):
    """Three seasons: teams 1-3 play in 2000-01; in 2001-02 team 3 is missing and the new team 4 appears."""
    clean.save_games(pd.concat([
        games(game("g1", "2000-10-31", 1, 2, 1), game("g2", "2000-11-01", 2, 3, 1), game("g3", "2000-11-03", 3, 1, 0)),
        games(game("h1", "2001-10-30", 1, 2, 0, season="2001-02"), game("h2", "2001-10-31", 4, 1, 1, season="2001-02")),
        games(game("i1", "2002-10-29", 3, 4, 1, season="2002-03")),
    ], ignore_index=True), processed_dir)


def test_ratings_carry_over_to_the_next_season(tmp_path):
    write_seasons(tmp_path)
    out, state = elo.elo_seasons(processed_dir=tmp_path)

    # ratings at the end of 2000-01, calculated by hand with the same formula
    first = elo.EloState()
    elo.add_elo(clean.load_games("2000-01", tmp_path).drop(columns=elo.ELO_COLUMNS, errors="ignore"), first)
    first.new_season()

    h1 = out[out["game_id"] == "h1"].iloc[0]
    assert h1["home_elo"] == pytest.approx(first.rating(1))   # team 1 starts 2001-02 with its pulled-back rating
    assert h1["away_elo"] == pytest.approx(first.rating(2))
    assert h1["home_elo"] != 1500
    h2 = out[out["game_id"] == "h2"].iloc[0]
    assert h2["home_elo"] == 1500                              # team 4 has no earlier rating: the default


def test_a_team_that_is_missing_for_a_season_keeps_a_pulled_back_rating(tmp_path):
    write_seasons(tmp_path)
    out, _ = elo.elo_seasons(processed_dir=tmp_path)

    end_2000 = elo.EloState()
    elo.add_elo(clean.load_games("2000-01", tmp_path).drop(columns=elo.ELO_COLUMNS, errors="ignore"), end_2000)
    team3 = end_2000.rating(3)
    i1 = out[out["game_id"] == "i1"].iloc[0]
    # team 3 did not play in 2001-02: pulled back twice, once for each new season
    assert i1["home_elo"] == pytest.approx(1500 + 0.75 ** 2 * (team3 - 1500))


def test_the_season_files_get_the_two_columns(tmp_path):
    write_seasons(tmp_path)
    out, _ = elo.elo_seasons(processed_dir=tmp_path)

    assert sorted(p.name for p in tmp_path.glob("*")) == ["games_2000-01.csv", "games_2001-02.csv", "games_2002-03.csv"]
    for season in ["2000-01", "2001-02", "2002-03"]:
        saved = clean.load_games(season, tmp_path)
        assert list(saved.columns[-2:]) == ["home_elo", "away_elo"]
        assert saved[elo.ELO_COLUMNS].notna().all().all()
    assert clean.load_games("2000-01", tmp_path).loc[0, "home_elo"] == 1500
    assert len(clean.load_games(processed_dir=tmp_path)) == len(out) == 6

    again, _ = elo.elo_seasons(processed_dir=tmp_path)  # running it again gives the same result
    pd.testing.assert_frame_equal(again, out)


def test_calculating_only_up_to_a_season_leaves_the_later_files_alone(tmp_path):
    write_seasons(tmp_path)
    before = (tmp_path / "games_2002-03.csv").read_text()
    elo.elo_seasons("2001-02", tmp_path)

    assert (tmp_path / "games_2002-03.csv").read_text() == before
    assert "home_elo" in clean.load_games("2001-02", tmp_path)
    with pytest.raises(ValueError, match="not in"):
        elo.elo_seasons("1999-00", tmp_path)


def test_a_missing_season_file_in_the_middle_is_an_error(tmp_path):
    write_seasons(tmp_path)
    (tmp_path / "games_2001-02.csv").unlink()
    with pytest.raises(ValueError, match="2001-02"):
        elo.elo_seasons(processed_dir=tmp_path)


def test_no_cleaned_data_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m src.clean"):
        elo.elo_seasons(processed_dir=tmp_path)
