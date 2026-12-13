from datetime import date

import pandas as pd
import pytest

import config
from src import download as dl


def fake_season(season, kind="games"):
    """Two games, two rows each, in the same shape the fetch function returns for this kind."""
    rows = []
    for game_id, day, home, away in [("0022400001", "2024-10-22", 1, 2), ("0022400002", "2024-10-23", 2, 1)]:
        for team, matchup, wl, pts in [(home, "H vs. A", "W", 110), (away, "A @ H", "L", 100)]:
            if kind == "games":
                row = {c: 0 for c in dl.EXPECTED_COLUMNS}
                row.update(SEASON_ID="22024", TEAM_ID=team, GAME_ID=game_id, GAME_DATE=day,
                           MATCHUP=matchup, WL=wl, PTS=pts)
            else:
                row = {"GAME_ID": game_id, "TEAM_ID": team}
                row.update({c: 0.5 for c in dl.TEAM_LOG_KINDS[kind]["stats"]})
            rows.append(row)
    return pd.DataFrame(rows)


def recording_fetch(calls):
    """A fetch function that records (kind, season) instead of calling the API."""
    def fetch(season, kind="games", **kwargs):
        calls.append((kind, season))
        return fake_season(season, kind)
    return fetch


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr(config, "API_SLEEP_SECONDS", 0)
    monkeypatch.setattr(config, "CURRENT_SEASON", "2026-27")


def test_season_label_and_parse():
    assert dl.season_label(2024) == "2024-25"
    assert dl.season_label(1999) == "1999-00"
    assert dl.season_start_year("1999-00") == 1999
    with pytest.raises(ValueError):
        dl.season_start_year("2024-26")


def test_current_season_switches_in_october():
    assert dl.current_season(date(2026, 9, 30)) == "2025-26"
    assert dl.current_season(date(2026, 10, 1)) == "2026-27"
    assert dl.current_season(date(2027, 3, 1)) == "2026-27"


def test_season_range():
    assert dl.season_range("1998-99", "2001-02") == ["1998-99", "1999-00", "2000-01", "2001-02"]
    with pytest.raises(ValueError):
        dl.season_range("2024-25", "2023-24")


def test_cached_seasons_are_skipped_except_current(tmp_path, no_sleep):
    calls = []
    fetch = recording_fetch(calls)

    dl.download("2024-25", "2026-27", raw_dir=tmp_path, fetch=fetch, kinds=["games"])
    assert calls == [("games", "2024-25"), ("games", "2025-26"), ("games", "2026-27")]

    calls.clear()
    dl.download("2024-25", "2026-27", raw_dir=tmp_path, fetch=fetch, kinds=["games"])
    assert calls == [("games", "2026-27")]

    calls.clear()
    dl.download("2024-25", "2026-27", force=True, raw_dir=tmp_path, fetch=fetch, kinds=["games"])
    assert calls == [("games", "2024-25"), ("games", "2025-26"), ("games", "2026-27")]


def test_empty_season_is_not_saved(tmp_path, no_sleep):
    dl.download("2026-27", "2026-27", raw_dir=tmp_path, kinds=["games"],
                fetch=lambda s, **kw: fake_season(s).iloc[0:0])
    assert not dl.raw_path("2026-27", tmp_path).exists()


def test_cache_round_trip_keeps_ids_as_strings(tmp_path):
    dl.save_raw(fake_season("2024-25"), "2024-25", tmp_path)
    df = dl.load_raw("2024-25", tmp_path)
    assert df["GAME_ID"].iloc[0] == "0022400001"
    assert pd.api.types.is_datetime64_any_dtype(df["GAME_DATE"])
    assert not list(tmp_path.glob("*.tmp"))


def test_every_kind_gets_its_own_file(tmp_path, no_sleep):
    calls = []
    fetched = dl.download("2024-25", "2025-26", raw_dir=tmp_path, fetch=recording_fetch(calls))

    assert set(calls) == {(kind, season) for kind in dl.ALL_KINDS for season in ["2024-25", "2025-26"]}
    assert fetched == calls
    assert calls[0][0] == "games" and calls[1][0] == "games"  # games first, the other kinds are checked against it
    for kind in dl.ALL_KINDS:
        assert dl.raw_path("2024-25", tmp_path, kind).name == f"{kind}_2024-25.csv"
        assert dl.raw_path("2024-25", tmp_path, kind).exists()


def test_kinds_are_cached_separately(tmp_path, no_sleep):
    calls = []
    fetch = recording_fetch(calls)
    dl.download("2025-26", "2025-26", raw_dir=tmp_path, fetch=fetch, kinds=["games"])

    calls.clear()
    dl.download("2025-26", "2025-26", raw_dir=tmp_path, fetch=fetch, kinds=["games", "advanced"])
    assert calls == [("advanced", "2025-26")]  # games is cached, advanced is new


def test_kind_cache_round_trip_keeps_ids_as_strings(tmp_path):
    dl.save_raw(fake_season("2024-25", "advanced"), "2024-25", tmp_path, "advanced")
    df = dl.load_raw("2024-25", tmp_path, "advanced")
    assert df["GAME_ID"].iloc[0] == "0022400001"
    assert list(df.columns) == dl.KEYS + dl.TEAM_LOG_KINDS["advanced"]["stats"]


def test_unknown_kind_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unknown kinds"):
        dl.download("2024-25", "2024-25", raw_dir=tmp_path, kinds=["games", "nope"])


def test_other_kinds_must_cover_the_same_games(tmp_path, caplog):
    dl.save_raw(fake_season("2024-25"), "2024-25", tmp_path)
    advanced = fake_season("2024-25", "advanced")

    assert dl.same_games_as_cached(advanced, "2024-25", "advanced", tmp_path)
    assert not dl.same_games_as_cached(advanced.iloc[:-1], "2024-25", "advanced", tmp_path)
    assert "only in the games file" in caplog.text
    # nothing to compare with when the games file is not cached
    assert dl.same_games_as_cached(advanced.iloc[:-1], "2023-24", "advanced", tmp_path)


def test_kind_definitions_are_consistent():
    for kind, spec in dl.TEAM_LOG_KINDS.items():
        assert len(spec["stats"]) == len(set(spec["stats"])), kind
        assert not set(spec["stats"]) & set(dl.KEYS), kind
        assert not any(c.endswith("_RANK") or c.startswith("E_") for c in spec["stats"]), kind
    assert dl.ALL_KINDS[0] == "games" and set(config.DOWNLOAD_KINDS) <= set(dl.ALL_KINDS)
