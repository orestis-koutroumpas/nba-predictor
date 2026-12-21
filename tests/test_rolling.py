import numpy as np
import pandas as pd
import pytest

from src import rolling as rl

BOS, NYK, MIA = 1, 2, 3


def game(gid, date, season, home, away, home_pts, away_pts, overtimes=0):
    """One cleaned game. Shooting stats are fixed except points, which drive the result."""
    row = {"game_id": gid, "season": season, "game_date": pd.Timestamp(date),
           "home_team_id": home, "away_team_id": away, "home_pts": home_pts, "away_pts": away_pts,
           "home_win": int(home_pts > away_pts), "margin": home_pts - away_pts,
           "overtimes": overtimes, "neutral_site": 0}
    for side, fgm in [("home", 40), ("away", 36)]:
        row.update({f"{side}_fgm": fgm, f"{side}_fga": 88, f"{side}_fg3m": 12, f"{side}_ftm": 18,
                    f"{side}_fta": 22, f"{side}_tov": 13, f"{side}_oreb": 10, f"{side}_dreb": 33,
                    f"{side}_poss": 100})
    return row


@pytest.fixture
def season_games():
    return pd.DataFrame([
        game("01", "2024-10-22", "2024-25", BOS, NYK, 110, 100),
        game("02", "2024-10-23", "2024-25", MIA, BOS, 105, 99),   # BOS back-to-back
        game("03", "2024-10-26", "2024-25", BOS, MIA, 120, 101),
        game("04", "2024-10-28", "2024-25", NYK, BOS, 95, 112),
        game("05", "2024-10-30", "2024-25", BOS, NYK, 101, 102, overtimes=1),
    ])


def bos(df, gid):
    """BOS's columns for one game, without the home_/away_ prefix."""
    r = df.set_index("game_id").loc[gid]
    side = "home" if r["home_team_id"] == BOS else "away"
    return {c: r[f"{side}_{c}"] for c in rl.team_columns()}


def test_first_game_has_no_history(season_games):
    f = bos(rl.add_rolling(season_games), "01")
    assert f["games_played"] == 0
    assert np.isnan(f["win_pct_season"]) and np.isnan(f["net_rtg_last5"])
    assert f["rest_days"] == rl.REST_CAP and f["back_to_back"] == 0


def test_values_use_only_earlier_games(season_games):
    out = rl.add_rolling(season_games)
    f = bos(out, "04")  # before game 04 BOS played 01 (W +10), 02 (L -6), 03 (W +19)
    assert f["games_played"] == 3
    assert f["win_pct_season"] == pytest.approx(2 / 3)
    assert f["margin_season"] == pytest.approx((10 - 6 + 19) / 3)
    assert f["off_rtg_season"] == pytest.approx(100 * (110 + 99 + 120) / 300)
    # last 5 and season are the same this early
    assert f["net_rtg_last5"] == pytest.approx(f["net_rtg_season"])


def test_no_leakage_when_future_games_are_removed(season_games):
    full = rl.add_rolling(season_games)
    for cut in season_games["game_date"].unique()[1:]:
        past = rl.add_rolling(season_games[season_games["game_date"] < cut])
        cols = rl.rolling_columns()
        pd.testing.assert_frame_equal(full.loc[past.index, cols], past[cols])


def test_short_window():
    games = pd.DataFrame([game(f"{i:02d}", f"2024-11-{i + 1:02d}", "2024-25", BOS, NYK, 100 + i, 100 - i)
                          for i in range(1, 8)])
    state = rl.TeamState(windows=[3])
    out = rl.add_rolling(games, state)
    last = out.iloc[-1]  # BOS won the previous games by 2*i points, i = 4, 5, 6 in the last three
    assert last["home_margin_last3"] == pytest.approx((8 + 10 + 12) / 3)


def test_rest_and_back_to_back(season_games):
    out = rl.add_rolling(season_games)
    assert bos(out, "02")["back_to_back"] == 1 and bos(out, "02")["rest_days"] == 1
    assert bos(out, "03")["rest_days"] == 3 and bos(out, "03")["back_to_back"] == 0
    # before 10-30: 10-23, 10-26 and 10-28 are within 7 days, 10-22 is 8 days before
    assert bos(out, "05")["games_last_7"] == 3


def test_pace_accounts_for_overtime(season_games):
    nxt = pd.concat([season_games, pd.DataFrame([game("06", "2024-11-01", "2024-25", BOS, MIA, 100, 90)])],
                    ignore_index=True)
    f = bos(rl.add_rolling(nxt), "06")
    # every game has 100 possessions a side; five games, one with an overtime: 48 * 500 / (5 * 48 + 5)
    assert f["pace_season"] == pytest.approx(48 * 500 / 245)


def test_new_season_starts_empty_and_keeps_previous_season(season_games):
    nxt = game("10", "2025-10-21", "2025-26", BOS, NYK, 100, 90)
    out = rl.add_rolling(pd.concat([season_games, pd.DataFrame([nxt])], ignore_index=True))
    f = bos(out, "10")
    assert f["games_played"] == 0 and np.isnan(f["win_pct_season"])
    assert f["win_pct_prev"] == pytest.approx(3 / 5)
    assert f["rest_days"] == rl.REST_CAP


def test_team_that_skipped_a_season_has_no_previous_season(season_games):
    later = game("20", "2026-10-21", "2026-27", BOS, NYK, 100, 90)  # 2025-26 not played
    out = rl.add_rolling(pd.concat([season_games, pd.DataFrame([later])], ignore_index=True))
    assert np.isnan(bos(out, "20")["win_pct_prev"])


def h2h(out, gid):
    r = out.set_index("game_id").loc[gid]
    return r["h2h_games"], r["h2h_win_pct"], r["h2h_margin"]


def test_head_to_head_uses_earlier_meetings_from_the_home_side(season_games):
    out = rl.add_rolling(season_games)
    assert h2h(out, "01") == (0, 0.5, 0.0)                    # never met: an even record
    # BOS-NYK: 01 BOS won by 10 at home; 04 is in New York, so seen from NYK it is a loss by 10
    assert h2h(out, "04") == (1, 0.0, -10.0)
    # before 05 (in Boston): BOS won 01 by 10 and 04 by 17
    assert h2h(out, "05") == (2, 1.0, pytest.approx(13.5))


def test_head_to_head_looks_back_one_season_only(season_games):
    later = [game("10", "2025-10-21", "2025-26", BOS, NYK, 100, 90),
             game("20", "2026-10-21", "2026-27", BOS, NYK, 100, 90),
             game("30", "2028-10-21", "2028-29", BOS, NYK, 100, 90)]
    out = rl.add_rolling(pd.concat([season_games, pd.DataFrame(later)], ignore_index=True))
    assert h2h(out, "10")[0] == 3                              # the three meetings of 2024-25
    assert h2h(out, "20") == (1, 1.0, 10.0)                    # only 2025-26, 2024-25 is too old
    assert h2h(out, "30") == (0, 0.5, 0.0)                     # nothing in 2027-28 or 2028-29


def test_head_to_head_never_uses_the_game_itself(season_games):
    changed = season_games.copy()
    changed.loc[4, ["home_pts", "away_pts", "home_win"]] = [150, 60, 1]  # the last BOS-NYK game
    pd.testing.assert_frame_equal(rl.add_rolling(season_games)[rl.H2H_COLUMNS],
                                  rl.add_rolling(changed)[rl.H2H_COLUMNS])


def test_calculating_twice_replaces_the_columns(season_games):
    once = rl.add_rolling(season_games)
    pd.testing.assert_frame_equal(rl.add_rolling(once), once)


def test_streak_counts_the_results_in_a_row_before_the_game(season_games):
    out = rl.add_rolling(season_games)
    # BOS: won 01, lost 02, won 03, won 04
    assert [bos(out, g)["streak"] for g in ["01", "02", "03", "04", "05"]] == [0, 1, -1, 1, 2]


def test_losing_streak_is_negative_and_a_new_season_starts_at_zero(season_games):
    later = [game("06", "2024-11-01", "2024-25", BOS, NYK, 90, 100), game("07", "2024-11-03", "2024-25", BOS, NYK, 90, 100),
             game("08", "2024-11-05", "2024-25", BOS, NYK, 90, 100), game("10", "2025-10-21", "2025-26", BOS, NYK, 100, 90)]
    out = rl.add_rolling(pd.concat([season_games, pd.DataFrame(later)], ignore_index=True))
    assert bos(out, "08")["streak"] == -3   # lost 05, 06 and 07
    assert bos(out, "10")["streak"] == 0
