"""Figures for the paper.

Every figure is a small-multiple grid over models, because the comparison the
reader needs is across architectures at matched pruning ratios. Within a panel
there is a single series, so no legend is needed; where two series appear
(observed vs fitted, in-distribution vs out-of-distribution) they are both
colour-coded and distinguished by marker or position, so identity never rests
on colour alone.

The categorical palette is validated colourblind-safe against a light print
surface: adjacent-pair separation is above the CVD floor under protanopia,
deuteranopia and tritanopia, and every hue clears 3:1 contrast on white.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import ALL_MODELS, FIGURES_DIR
from .law import fit_law, predict

__all__ = [
    "PALETTE",
    "set_style",
    "plot_performance_grid",
    "plot_fitted_laws",
    "plot_speedup_grid",
    "plot_transfer_errors",
]

#: Categorical hues, assigned in fixed order and never cycled.
#: Validated: min adjacent CVD dE 12.2, normal-vision dE 23.6, contrast >= 3:1.
PALETTE = {
    "primary": "#3B6DD1",   # observed data, single-series panels
    "secondary": "#D97A1E",  # held-out data, second series
    "tertiary": "#00A08A",   # third series where one exists
    "fit": "#1A1A19",        # fitted curve: ink, not a series colour
    "grid": "#D8D8D4",
    "muted": "#6B6B66",
}

#: Fixed hue order for the three pruning families.
METHOD_COLORS = {
    "Unstructured": PALETTE["primary"],
    "DepthPruning": PALETTE["secondary"],
    "WidthPruning": PALETTE["tertiary"],
}


def set_style(base_font: int = 11) -> None:
    """Apply the shared figure style.

    Grid and axes are recessive so the data carries the visual weight; the font
    stack matches the paper's serif body text.
    """
    matplotlib.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.size": base_font,
            "font.family": "serif",
            "axes.titlesize": base_font + 2,
            "axes.labelsize": base_font + 1,
            "axes.edgecolor": PALETTE["muted"],
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.6,
            "grid.alpha": 0.7,
            "xtick.labelsize": base_font - 1,
            "ytick.labelsize": base_font - 1,
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "legend.frameon": False,
            "legend.fontsize": base_font,
            "lines.linewidth": 2.0,
            "lines.markersize": 5,
        }
    )


def _grid(models: list[str], ncols: int | None = None, panel=(2.6, 2.2)):
    """Build a small-multiple grid sized to the number of models."""
    n = len(models)
    ncols = ncols or int(np.ceil(n / 2))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(panel[0] * ncols, panel[1] * nrows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    return fig, axes, nrows, ncols


def _finalise(fig, axes, nrows, ncols, n_used, xlabel, ylabel):
    """Label only the outer panels and hide unused cells."""
    for idx in range(n_used, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)
    for r in range(nrows):
        axes[r][0].set_ylabel(ylabel)
    for c in range(ncols):
        bottom = min(nrows - 1, (n_used - 1 - c) // ncols)
        axes[bottom][c].set_xlabel(xlabel)
    fig.subplots_adjust(wspace=0.12, hspace=0.28)
    return fig


def _save(fig, path: str | Path | None):
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
    return fig


def plot_performance_grid(
    df: pd.DataFrame,
    task: str = "Average",
    models: list[str] | None = None,
    path: str | Path | None = None,
):
    """Observed downstream performance against pruning ratio, one panel per model.

    Reproduces Figure 1A and its per-task appendix variants.
    """
    set_style()
    models = [m for m in (models or ALL_MODELS) if m in set(df["model"])]
    pooled = df.groupby(["model", "compression_ratio"])[task].mean().reset_index()

    fig, axes, nrows, ncols = _grid(models)
    for i, model in enumerate(models):
        ax = axes[i // ncols][i % ncols]
        panel = pooled[pooled["model"] == model].sort_values("compression_ratio")
        ax.plot(
            panel["compression_ratio"],
            panel[task],
            marker="o",
            linestyle="--",
            color=PALETTE["primary"],
        )
        ax.set_title(model)

    _finalise(fig, axes, nrows, ncols, len(models), "Pruning ratio", "Performance")
    return _save(fig, path)


def plot_fitted_laws(
    df: pd.DataFrame,
    task: str = "Average",
    models: list[str] | None = None,
    train_max_ratio: float = 0.5,
    path: str | Path | None = None,
):
    """Fitted law against observed scores, with the train/test split marked.

    The law is fitted on ratios at or below ``train_max_ratio`` and drawn across
    the full range, so the curve beyond the split is a genuine extrapolation.
    Training points, held-out points and the fitted curve are distinguished by
    colour *and* by marker, so the split is legible in greyscale.

    Reproduces Figure 2.
    """
    set_style()
    models = [m for m in (models or ALL_MODELS) if m in set(df["model"])]
    pooled = (
        df.groupby(["model", "compression_ratio"])[[task, f"{task}_base"]]
        .mean()
        .reset_index()
    )

    fig, axes, nrows, ncols = _grid(models)
    for i, model in enumerate(models):
        ax = axes[i // ncols][i % ncols]
        panel = pooled[pooled["model"] == model].sort_values("compression_ratio")
        train = panel[panel["compression_ratio"] <= train_max_ratio]
        test = panel[panel["compression_ratio"] > train_max_ratio]

        ax.scatter(
            train["compression_ratio"], train[task],
            color=PALETTE["primary"], marker="o", s=26, zorder=3, label="Train",
        )
        ax.scatter(
            test["compression_ratio"], test[task],
            color=PALETTE["secondary"], marker="^", s=30, zorder=3, label="Held out",
        )

        if len(train) >= 3 and train["compression_ratio"].nunique() >= 2:
            law = fit_law(train[task], train[f"{task}_base"], train["compression_ratio"])
            grid = np.linspace(
                panel["compression_ratio"].min(), panel["compression_ratio"].max(), 100
            )
            ax.plot(
                grid,
                predict(np.full_like(grid, panel[f"{task}_base"].iloc[0]), grid,
                        law.alpha, law.p0),
                color=PALETTE["fit"], linewidth=1.6, label="Pruning law",
            )
        ax.set_title(model)

    _finalise(fig, axes, nrows, ncols, len(models), "Pruning ratio", "Performance")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.02))
    fig.subplots_adjust(bottom=0.20)
    return _save(fig, path)


def plot_speedup_grid(
    runtime_df: pd.DataFrame,
    models: list[str] | None = None,
    path: str | Path | None = None,
):
    """Measured inference speedup against pruning ratio, one panel per model.

    Only models with measured runtimes appear; see ``runtime.py`` for why the
    paper's ten-panel version is not reproduced here.
    """
    set_style()
    present = list(dict.fromkeys(runtime_df["model"]))
    models = [m for m in (models or present) if m in set(present)]
    pooled = (
        runtime_df.groupby(["model", "compression_ratio"])["speedup"]
        .mean()
        .reset_index()
    )

    fig, axes, nrows, ncols = _grid(models, ncols=min(len(models), 3))
    for i, model in enumerate(models):
        ax = axes[i // ncols][i % ncols]
        panel = pooled[pooled["model"] == model].sort_values("compression_ratio")
        ax.plot(
            panel["compression_ratio"], panel["speedup"],
            marker="o", linestyle="--", color=PALETTE["primary"],
        )
        ax.axhline(1.0, color=PALETTE["muted"], linewidth=0.8, linestyle=":")
        ax.set_title(model)

    _finalise(fig, axes, nrows, ncols, len(models), "Pruning ratio", "Speedup")
    return _save(fig, path)


def plot_transfer_errors(
    transfer_df: pd.DataFrame,
    path: str | Path | None = None,
):
    """Grouped bars of in-distribution vs out-of-distribution transfer error.

    One facet per task, one bar pair per held-out model. Reproduces Figure 4.
    """
    set_style()
    tasks = list(dict.fromkeys(transfer_df["Task"]))
    fig, axes = plt.subplots(
        1, len(tasks), figsize=(3.2 * len(tasks), 2.8), sharey=True, squeeze=False
    )

    for j, task in enumerate(tasks):
        ax = axes[0][j]
        panel = transfer_df[transfer_df["Task"] == task]
        x = np.arange(len(panel))
        width = 0.38
        ax.bar(x - width / 2, panel["ood_rmse"], width,
               color=PALETTE["secondary"], label="Out-of-distribution")
        ax.bar(x + width / 2, panel["id_rmse"], width,
               color=PALETTE["primary"], label="In-distribution")
        ax.set_xticks(x)
        ax.set_xticklabels(panel["Model"], rotation=45, ha="right")
        ax.set_title(task)
        ax.grid(axis="x", visible=False)
        if j == 0:
            ax.set_ylabel("Test error (RMSE)")

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.04))
    fig.subplots_adjust(wspace=0.12, bottom=0.34)
    return _save(fig, path)
