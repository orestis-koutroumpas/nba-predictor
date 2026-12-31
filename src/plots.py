"""Plot helpers shared by the notebooks, the report and the training runs.

Report figures are saved to report/figures/. The charts of a training run are saved inside the run folder
(models/runs/<run>/figures/) by `python -m src.train`; to make them for a run that has none:
    python -m src.plots <run folder or name>
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score, roc_curve

import config

plt.rcParams.update({
    "figure.figsize": (8, 4),
    "figure.dpi": 100,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
})


def save(fig, name: str, folder=None) -> Path:
    """Save a figure as <name>.png in `folder` (default report/figures/). Returns the file."""
    folder = Path(config.FIGURES_DIR if folder is None else folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def _ax(ax):
    if ax is None:
        fig, ax = plt.subplots()
        return fig, ax
    return ax.figure, ax


def line_by_season(series: dict, title: str = "", ylabel: str = "", hline=None, ax=None):
    """One line per entry of `series` ({label: Series indexed by season})."""
    fig, ax = _ax(ax)
    for label, s in series.items():
        ax.plot(s.index, s.values, marker="o", markersize=3, label=label)
    if hline is not None:
        ax.axhline(hline, color="grey", linestyle="--", linewidth=1)
    ax.set(title=title, ylabel=ylabel, xlabel="")
    seasons = list(next(iter(series.values())).index)
    ax.set_xticks([seasons[i] for i in range(0, len(seasons), 3)])
    ax.tick_params(axis="x", rotation=45)
    if len(series) > 1:
        ax.legend()
    return fig


def hist(values, bins=50, title: str = "", xlabel: str = "", ax=None):
    fig, ax = _ax(ax)
    ax.hist(values, bins=bins, color="tab:blue", alpha=0.8)
    ax.set(title=title, xlabel=xlabel, ylabel="Games")
    return fig


def bars(table: pd.DataFrame, title: str = "", ylabel: str = "", hline=None, ylim=None, ax=None):
    """Bars per row of `table`; several columns give grouped bars."""
    fig, ax = _ax(ax)
    table.plot.bar(ax=ax, rot=0, width=0.75)
    if hline is not None:
        ax.axhline(hline, color="grey", linestyle="--", linewidth=1)
    ax.set(title=title, ylabel=ylabel, xlabel=table.index.name or "")
    if ylim is not None:
        ax.set_ylim(*ylim)
    if table.shape[1] == 1:
        ax.get_legend().remove()
    else:
        ax.legend(ncol=table.shape[1], loc="upper left")
    return fig


def scatter(x, y, title: str = "", xlabel: str = "", ylabel: str = "", ax=None):
    fig, ax = _ax(ax)
    ax.scatter(x, y, s=10, alpha=0.5)
    r = np.corrcoef(x, y)[0, 1]
    ax.set(title=f"{title} (r = {r:.2f})" if title else f"r = {r:.2f}", xlabel=xlabel, ylabel=ylabel)
    return fig


def corr_heatmap(corr: pd.DataFrame, title: str = ""):
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.6 else "black")
    ax.grid(False)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8)
    return fig


def calibration_chart(tables: dict, title: str = "Calibration on the validation seasons", columns: int = 3):
    """Predicted against actual home win rate, one panel per model.

    `tables` is {model: calibration table} as written to <model>/calibration.csv: the columns
    mean_predicted, observed_rate and model, where model is the name alone (raw) or "name (sigmoid)" /
    "name (isotonic)". Each panel draws every version the table has, and the dashed diagonal is perfect calibration.
    """
    # colour and marker of the three versions of a model: its raw output, then the two calibrated ones
    style = {"raw": ("#555555", "o"), "sigmoid": ("#0072B2", "s"), "isotonic": ("#E69F00", "^")}
    rows = math.ceil(len(tables) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4.3 * columns, 4 * rows), sharex=True, sharey=True, squeeze=False)
    cells = list(axes.flat)
    for ax, (name, table) in zip(cells, tables.items()):
        ax.plot([0, 1], [0, 1], color="#bbbbbb", linewidth=1, linestyle="--", zorder=1)
        for version, (colour, marker) in style.items():
            part = table[table["model"] == (name if version == "raw" else f"{name} ({version})")]
            if len(part):
                ax.plot(part["mean_predicted"], part["observed_rate"], color=colour, marker=marker, markersize=5,
                        linewidth=1.6, label=version, markeredgecolor="white", markeredgewidth=0.8)
        ax.set_title(name.replace("_", " "), fontsize=11, loc="left", fontweight="normal")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    cells[0].legend(frameon=False, loc="upper left", fontsize=9)
    for ax in cells[len(tables):]:   # the unused cells of the last row
        ax.axis("off")
    fig.supxlabel("predicted home win probability (mean in bin)")
    fig.supylabel("actual home win rate in bin")
    fig.suptitle(title, x=0.07, ha="left", fontsize=13)
    fig.tight_layout()
    return fig


# --- The charts of a training run ---
# Each one is drawn from the files a run folder holds; `save_run_figures` makes them all.
# A model is drawn in the version the run kept (raw, or the calibrated one), and Elo only is always the dashed grey line.

def _style(name: str) -> dict:
    """Colour and line style of a model, the same in every chart. The colours (Okabe-Ito, which stay apart for
    colour-blind readers) are given out in the order of config.MODEL_SELECTION, so a new model gets one by itself."""
    if name == "elo_only":
        return {"color": "#666666", "linestyle": "--"}
    colours = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442"]
    position = list(config.MODEL_SELECTION).index(name) if name in config.MODEL_SELECTION else 0
    return {"color": colours[position % len(colours)], "linestyle": "-"}


def _version_label(name: str, version: str) -> str:
    return name if version == "raw" else f"{name} ({version})"


def log_loss_by_season(results: pd.DataFrame, chosen: dict):
    """Mean log loss of each model in each validation season (lower is better). `results` is the run's results.csv.

    The gaps between the best models are smaller than the differences between seasons, which this shows directly.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    seasons = [s for s in results["season"].unique() if s != "mean"]
    for name, version in {**chosen, "elo_only": "baseline"}.items():
        rows = results[(results["model"] == name) & (results["version"] == version)].set_index("season")
        ax.plot(seasons, [rows.loc[s, "log_loss"] for s in seasons], marker="o", markersize=5, linewidth=1.6,
                label=f"{_version_label(name, version).replace('_', ' ')}  (mean {rows.loc['mean', 'log_loss']:.4f})",
                **_style(name))
    ax.set(title="Log loss by validation season", ylabel="log loss (lower is better)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def search_chart(name: str, table: pd.DataFrame):
    """The hyperparameter search of one model: every setting it tried. `table` is the model's search.csv.

    The first panel is the order of the search with the best log loss so far; every other panel is one setting
    against log loss, with the best setting marked. Settings that are far worse than the rest are cut off at the top.
    """
    known = ["log_loss", "log_loss_std", "mean_fit_time", "params", "iteration"]
    settings = [c for c in table.columns if c not in known]
    table = table.sort_values("iteration")
    top = table["log_loss"].quantile(0.9)
    cut = int((table["log_loss"] > top).sum())
    columns = 3
    rows = math.ceil((len(settings) + 1) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4.3 * columns, 3.6 * rows), sharey=True, squeeze=False)
    cells = list(axes.flat)
    colour = _style(name)["color"]
    best = table["log_loss"].idxmin()
    first = cells[0]
    first.scatter(table["iteration"], table["log_loss"], s=18, color=colour, alpha=0.7)
    first.step(table["iteration"], table["log_loss"].cummin(), where="post", color="#333333", linewidth=1.2)
    first.set(xlabel="iteration", ylabel="mean validation log loss")
    first.set_title("in the order tried (line: best so far)", loc="left", fontsize=10)
    for ax, setting in zip(cells[1:], settings):
        values = table[setting]
        if pd.api.types.is_numeric_dtype(values):
            x = values
            if (x > 0).all() and x.max() / x.min() >= 100:
                ax.set_xscale("log")
        else:   # a choice, such as the selection step: one column of dots per option
            options = sorted(values.astype(str).unique())
            x = values.astype(str).map({o: i for i, o in enumerate(options)}) + np.random.default_rng(0).uniform(-0.15, 0.15, len(values))
            ax.set_xticks(range(len(options)), options, rotation=20)
        ax.scatter(x, table["log_loss"], s=18, color=colour, alpha=0.7)
        ax.scatter(x[best], table.loc[best, "log_loss"], s=70, facecolor="none", edgecolor="#333333", linewidth=1.5)
        ax.set_title(setting.replace("model__", ""), loc="left", fontsize=10)
    for ax in cells[len(settings) + 1:]:
        ax.axis("off")
    first.set_ylim(table["log_loss"].min() - 0.0005, top)
    fig.suptitle(f"{name.replace('_', ' ')}: {len(table)} settings tried"
                 + (f" (the {cut} worst are cut off at the top)" if cut else ""), x=0.02, ha="left", fontsize=12)
    fig.tight_layout()
    return fig


def probability_histograms(predictions: pd.DataFrame, series: dict, columns: int = 3):
    """How the predicted home win probabilities are spread, one panel per model. `series` is {name: column of predictions}.

    The calibration chart says whether the probabilities are honest; this says how bold the model is.
    """
    rows = math.ceil(len(series) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4.3 * columns, 3.2 * rows), sharex=True, sharey=True, squeeze=False)
    cells = list(axes.flat)
    for ax, (name, label) in zip(cells, series.items()):
        ax.hist(predictions[label], bins=np.linspace(0, 1, 21), color=_style(name)["color"], alpha=0.85)
        ax.axvline(0.5, color="#bbbbbb", linewidth=1, linestyle="--")
        ax.set_title(label.replace("_", " "), loc="left", fontsize=10)
    for ax in cells[len(series):]:
        ax.axis("off")
    fig.supxlabel("predicted home win probability")
    fig.supylabel("validation games")
    fig.suptitle("Spread of the predicted probabilities", x=0.07, ha="left", fontsize=13)
    fig.tight_layout()
    return fig


def roc_curves(predictions: pd.DataFrame, series: dict):
    """ROC curves of all models on the pooled validation games, with the area under each (AUC) in the legend."""
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([0, 1], [0, 1], color="#bbbbbb", linewidth=1, linestyle="--")
    for name, label in series.items():
        fpr, tpr, _ = roc_curve(predictions["home_win"], predictions[label])
        auc = roc_auc_score(predictions["home_win"], predictions[label])
        ax.plot(fpr, tpr, linewidth=1.6, label=f"{label.replace('_', ' ')}  (AUC {auc:.3f})", **_style(name))
    ax.set(title="ROC curves, validation seasons pooled", xlabel="false positive rate", ylabel="true positive rate",
           xlim=(0, 1), ylim=(0, 1))
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    return fig


def columns_kept(kept: dict, top: int = 50):
    """Which columns each model uses (a dot per model and column), the columns most models agree on first.

    `kept` is {model: list of column names}. Only the `top` columns that most models keep are drawn.
    """
    counts = pd.Series([c for columns in kept.values() for c in columns]).value_counts()
    order = sorted(counts.index, key=lambda c: (-counts[c], c))[:top]
    fig, ax = plt.subplots(figsize=(1.2 * len(kept) + 4, 0.28 * len(order) + 2))
    for x, (name, columns) in enumerate(kept.items()):
        y = [i for i, c in enumerate(order) if c in set(columns)]
        ax.scatter([x] * len(y), y, s=40, color=_style(name)["color"])
    ax.set_xticks(range(len(kept)), [f"{n.replace('_', ' ')}\n({len(c)} columns)" for n, c in kept.items()], fontsize=9)
    ax.set_yticks(range(len(order)), order, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(-0.5, len(kept) - 0.5)
    ax.set_title(f"Columns used by each model (the {len(order)} most shared of {len(counts)})", loc="left", fontsize=11)
    fig.tight_layout()
    return fig


def log_loss_by_games_played(predictions: pd.DataFrame, games: pd.DataFrame, series: dict):
    """Log loss against how far into the season the games are: the fewest games played by either team, in bands.

    `games` has the game_id, home_games_played and away_games_played of the validation games. The rolling columns
    are least reliable at the start of a season, so the first band is expected to be the worst.
    """
    data = predictions.merge(games[["game_id", "home_games_played", "away_games_played"]], on="game_id")
    played = data[["home_games_played", "away_games_played"]].min(axis=1)
    edges, names = [-1, 9, 19, 39, 59, 200], ["0-9", "10-19", "20-39", "40-59", "60+"]
    band = pd.cut(played, edges, labels=names)
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, label in series.items():
        ax.plot(names, [log_loss(data.loc[band == b, "home_win"], data.loc[band == b, label], labels=[0, 1]) for b in names],
                marker="o", markersize=5, linewidth=1.6, label=label.replace("_", " "), **_style(name))
    ax.set_xticks(range(len(names)), [f"{b}\n({int((band == b).sum())} games)" for b in names])
    ax.set(title="Log loss by games played so far (fewest of the two teams)", xlabel="games played", ylabel="log loss (lower is better)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def log_loss_by_elo_gap(predictions: pd.DataFrame, games: pd.DataFrame, series: dict, bins: int = 6):
    """How much better (negative) or worse (positive) than Elo only each model is, by the Elo gap of the game.

    `games` has the game_id and elo_diff (home Elo minus away Elo). Games are cut into `bins` groups with the same
    number of games, from the biggest away favourites on the left to the biggest home favourites on the right.
    """
    data = predictions.merge(games[["game_id", "elo_diff"]], on="game_id")
    band, edges = pd.qcut(data["elo_diff"], bins, labels=False, retbins=True)
    names = [f"{edges[i]:.0f} to {edges[i + 1]:.0f}" for i in range(bins)]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axhline(0, color="#666666", linewidth=1, linestyle="--", label="elo only")
    for name, label in series.items():
        if name == "elo_only":
            continue
        diff = [log_loss(data.loc[band == b, "home_win"], data.loc[band == b, label], labels=[0, 1])
                - log_loss(data.loc[band == b, "home_win"], data.loc[band == b, "elo_only"], labels=[0, 1]) for b in range(bins)]
        ax.plot(names, diff, marker="o", markersize=5, linewidth=1.6, label=label.replace("_", " "), **_style(name))
    ax.set(title="Log loss against Elo only, by Elo gap (home minus away)", xlabel="Elo gap",
           ylabel="log loss minus Elo only (below the line = better)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def save_run_figures(run, games: pd.DataFrame | None = None) -> list[Path]:
    """Draw the charts of a training run into <run>/figures/ and return the files.

    `run` is a folder or the name of one in config.RUNS_DIR. The two charts about the games themselves (by games played,
    by Elo gap) need `games`, a table of the development games with game_id, elo_diff, home_games_played and
    away_games_played; without those columns they are left out.
    """
    run = Path(run)
    if not run.is_dir():
        run = Path(config.RUNS_DIR) / run
    chosen = {}
    for name in config.MODEL_SELECTION:
        if (run / name / "model.json").exists():
            calibration = json.loads((run / name / "model.json").read_text(encoding="utf-8"))["calibration"]
            chosen[name] = "raw" if calibration == "none" else calibration
    if not chosen:
        return []
    paths = []

    def add(fig, name):
        paths.append(save(fig, name, folder=run / "figures"))
        plt.close(fig)

    add(log_loss_by_season(pd.read_csv(run / "results.csv"), chosen), "log_loss_by_season")
    add(calibration_chart({n: pd.read_csv(run / n / "calibration.csv") for n in chosen}), "calibration")
    for name in chosen:
        search = pd.read_csv(run / name / "search.csv")
        if "iteration" in search.columns:   # runs made before the iteration was saved cannot draw this
            add(search_chart(name, search), f"search_{name}")

    series = {name: _version_label(name, version) for name, version in chosen.items()} | {"elo_only": "elo_only"}
    predictions = None
    for name, label in series.items():
        file = run / ("baselines" if name == "elo_only" else name) / "validation_probabilities.csv"
        part = pd.read_csv(file, dtype={"game_id": str}, usecols=lambda c, label=label: c in ("game_id", "home_win", label))
        predictions = part if predictions is None else predictions.merge(part[["game_id", label]], on="game_id")
    add(probability_histograms(predictions, series), "probability_histograms")
    add(roc_curves(predictions, series), "roc")
    kept = {n: json.loads((run / n / "model.json").read_text(encoding="utf-8"))["columns"] for n in chosen}
    add(columns_kept(kept), "columns_kept")
    if games is not None and {"game_id", "elo_diff", "home_games_played", "away_games_played"} <= set(games.columns):
        games = games.assign(game_id=games["game_id"].astype(str))
        add(log_loss_by_games_played(predictions, games, series), "log_loss_by_games_played")
        add(log_loss_by_elo_gap(predictions, games, series), "log_loss_by_elo_gap")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Make the charts of a training run.")
    parser.add_argument("run", help="a run folder, or its name in models/runs/")
    from src import evaluate
    paths = save_run_figures(parser.parse_args().run, evaluate.development_data())
    print("\n".join(map(str, paths)) or "That run has no models")


if __name__ == "__main__":
    main()
