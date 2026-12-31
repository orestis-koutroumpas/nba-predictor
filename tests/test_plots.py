import json

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

import config
from src import plots


def calibration_table(name, versions=("raw", "sigmoid")):
    rows = []
    for version in versions:
        label = name if version == "raw" else f"{name} ({version})"
        for i, p in enumerate([0.2, 0.5, 0.8]):
            rows.append({"low": i / 3, "high": (i + 1) / 3, "games": 100, "mean_predicted": p,
                         "observed_rate": p + 0.02, "model": label})
    return pd.DataFrame(rows)


def test_the_calibration_chart_has_a_panel_per_model_and_a_line_per_version():
    fig = plots.calibration_chart({"logreg": calibration_table("logreg"), "naive_bayes": calibration_table("naive_bayes")})
    panels = [ax for ax in fig.axes if ax.get_title(loc="left")]
    assert [ax.get_title(loc="left") for ax in panels] == ["logreg", "naive bayes"]
    # the diagonal, then raw and sigmoid
    assert [len(ax.lines) for ax in panels] == [3, 3]
    assert [t.get_text() for t in panels[0].get_legend().get_texts()] == ["raw", "sigmoid"]


def test_saving_a_figure_in_a_folder_returns_the_file(tmp_path):
    fig = plots.calibration_chart({"logreg": calibration_table("logreg")})
    path = plots.save(fig, "chart", folder=tmp_path / "new")
    assert path == tmp_path / "new" / "chart.png" and path.stat().st_size > 0


def test_a_run_without_models_has_no_charts(tmp_path):
    (tmp_path / "empty").mkdir()
    assert plots.save_run_figures(tmp_path / "empty") == []


# --- the charts of a whole run ---

SEASONS = ["2018-19", "2019-20"]


def fake_run(tmp_path, with_iteration=True):
    """A run folder with the files the charts read: two models (one calibrated), the baselines, a results table."""
    rng = np.random.default_rng(0)
    n = 120
    base = pd.DataFrame({"game_id": [f"{i:010d}" for i in range(n)], "season": np.repeat(SEASONS, n // 2),
                         "game_date": pd.date_range("2019-01-01", periods=n), "home_win": rng.integers(0, 2, n)})
    run = tmp_path / "20260101_000000_x"
    models = {"logreg": ("sigmoid", ["a", "b", "c"]), "boosting": ("none", ["a", "b", "c", "d", "e"])}
    for name, (calibration, columns) in models.items():
        (run / name).mkdir(parents=True)
        labels = [name] if calibration == "none" else [name, f"{name} (sigmoid)"]
        predictions = base.assign(**{label: rng.uniform(0.1, 0.9, n) for label in labels})
        predictions.to_csv(run / name / "validation_probabilities.csv", index=False)
        pd.concat([calibration_table(name, ("raw", "sigmoid"))]).to_csv(run / name / "calibration.csv", index=False)
        (run / name / "model.json").write_text(json.dumps({"calibration": calibration, "columns": columns}))
        search = pd.DataFrame({"log_loss": rng.uniform(0.62, 0.65, 8), "log_loss_std": 0.01, "mean_fit_time": 1.0,
                               "params": "x", "model__alpha": 10 ** rng.uniform(-2, 2, 8),
                               "select": rng.choice(["RFE(15)", "'passthrough'"], 8)})
        if with_iteration:
            search.insert(4, "iteration", rng.permutation(8))
        search.to_csv(run / name / "search.csv", index=False)
    (run / "baselines").mkdir()
    base.assign(always_home=0.56, elo_only=rng.uniform(0.2, 0.8, n)).to_csv(run / "baselines" / "validation_probabilities.csv", index=False)
    rows = [(m, v, s, 0.62 + 0.01 * i) for i, (m, v) in enumerate([("logreg", "sigmoid"), ("boosting", "raw"), ("elo_only", "baseline")])
            for s in SEASONS + ["mean"]]
    pd.DataFrame(rows, columns=["model", "version", "season", "log_loss"]).to_csv(run / "results.csv", index=False)
    games = base[["game_id"]].assign(elo_diff=rng.normal(0, 100, n), home_games_played=rng.integers(0, 82, n),
                                     away_games_played=rng.integers(0, 82, n))
    return run, games


def test_a_run_gets_every_chart_that_its_files_allow(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path)
    run, games = fake_run(tmp_path)
    names = sorted(p.stem for p in plots.save_run_figures(run.name, games))
    assert names == ["calibration", "columns_kept", "log_loss_by_elo_gap", "log_loss_by_games_played", "log_loss_by_season",
                     "probability_histograms", "roc", "search_boosting", "search_logreg"]
    assert all((run / "figures" / f"{n}.png").stat().st_size > 0 for n in names)


def test_the_charts_about_the_games_need_the_game_table_and_old_searches_have_no_chart(tmp_path):
    run, games = fake_run(tmp_path, with_iteration=False)
    names = {p.stem for p in plots.save_run_figures(run)}
    assert names == {"calibration", "columns_kept", "log_loss_by_season", "probability_histograms", "roc"}
    assert "log_loss_by_elo_gap" not in {p.stem for p in plots.save_run_figures(run, games.drop(columns="elo_diff"))}


def test_the_search_chart_has_a_panel_for_the_order_and_one_per_setting():
    table = pd.DataFrame({"log_loss": [0.62, 0.63, 0.64, 0.7], "log_loss_std": 0.01, "mean_fit_time": 1.0, "params": "x",
                          "iteration": [2, 0, 1, 3], "model__alpha": [0.01, 1.0, 10.0, 100.0],
                          "select": ["RFE(15)", "RFE(15)", "'passthrough'", "RFE(50)"]})
    fig = plots.search_chart("logreg", table)
    assert [ax.get_title(loc="left") for ax in fig.axes if ax.axison][1:] == ["alpha", "select"]
    assert "1 worst are cut off" in fig.texts[0].get_text()   # the 0.70 setting is beyond the 90th percentile


def test_the_columns_chart_keeps_the_most_shared_columns_first():
    fig = plots.columns_kept({"a": ["x", "y", "z"], "b": ["x", "y"], "c": ["x"]}, top=2)
    assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == ["x", "y"]
