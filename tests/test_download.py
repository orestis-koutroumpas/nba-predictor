from datetime import date

import pandas as pd
import pytest

import config
from src import download as dl


def fake_season(season):
    """Two games, two rows each, in the same shape the API returns."""
    rows = []
    for game_id, day, home, away in [("0022400001", "2024-10-22", 1, 2), ("0022400002", "2024-10-23", 2, 1)]:
        for team, matchup, wl, pts in [(home, "H vs. A", "W", 110), (away, "A @ H", "L", 100)]:
            row = {c: 0 for c in dl.EXPECTED_COLUMNS}
            row.update(SEASON_ID="22024", TEAM_ID=team, GAME_ID=game_id, GAME_DATE=day,
                       MATCHUP=matchup, WL=wl, PTS=pts)
            rows.append(row)
    return pd.DataFrame(rows)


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

    def fetch(season, **kwargs):
        calls.append(season)
        return fake_season(season)

    dl.download("2024-25", "2026-27", raw_dir=tmp_path, fetch=fetch)
    assert calls == ["2024-25", "2025-26", "2026-27"]

    calls.clear()
    dl.download("2024-25", "2026-27", raw_dir=tmp_path, fetch=fetch)
    assert calls == ["2026-27"]

    calls.clear()
    dl.download("2024-25", "2026-27", force=True, raw_dir=tmp_path, fetch=fetch)
    assert calls == ["2024-25", "2025-26", "2026-27"]


def test_empty_season_is_not_saved(tmp_path, no_sleep):
    dl.download("2026-27", "2026-27", raw_dir=tmp_path, fetch=lambda s, **kw: fake_season(s).iloc[0:0])
    assert not dl.raw_path("2026-27", tmp_path).exists()


def test_cache_round_trip_keeps_ids_as_strings(tmp_path):
    dl.save_raw(fake_season("2024-25"), "2024-25", tmp_path)
    df = dl.load_raw("2024-25", tmp_path)
    assert df["GAME_ID"].iloc[0] == "0022400001"
    assert pd.api.types.is_datetime64_any_dtype(df["GAME_DATE"])
    assert not list(tmp_path.glob("*.tmp"))
