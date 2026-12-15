"""Plot helpers shared by the notebooks and the report. Figures are saved to report/figures/."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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


def save(fig, name: str) -> None:
    """Save a figure as report/figures/<name>.png."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / f"{name}.png", dpi=150, bbox_inches="tight")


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
