"""Loading and preprocessing of the raw evaluation dumps.

The pipeline is:

1. read the CSV and canonicalise model / method names,
2. map perplexity metrics into ``(0, 1)`` so every task is "higher is better",
3. clip scores away from 0 and 1 so the log transform is defined,
4. build the task-family aggregates,
5. optionally smooth the depth-pruning rows (see :func:`smooth_depth_pruning`),
6. attach each row's unpruned baseline as a ``<task>_base`` column.

Step 5 is the only non-obvious one; it is on by default because the published
coefficients depend on it. Pass ``smooth_depth=False`` to skip it.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    AVERAGE_TASKS,
    DATA_DIR,
    DEFAULT_RATIO_GRID,
    EPS,
    METHOD_RENAMES,
    MODEL_RENAMES,
    PERPLEXITY_TASKS,
    TASK_GROUPS,
)

__all__ = [
    "load_results",
    "load_baseline_methods",
    "load_runtime",
    "canonicalise_names",
    "normalise_perplexity",
    "clip_scores",
    "add_task_groups",
    "smooth_depth_pruning",
    "attach_baselines",
]


# --------------------------------------------------------------------------
# Individual preprocessing steps
# --------------------------------------------------------------------------


def canonicalise_names(df: pd.DataFrame) -> pd.DataFrame:
    """Map raw checkpoint and pruner identifiers to their display names."""
    df = df.copy()
    if "model" in df.columns:
        df["model"] = df["model"].replace(MODEL_RENAMES)
    if "method" in df.columns:
        df["method"] = df["method"].replace(METHOD_RENAMES)
    return df


def normalise_perplexity(df: pd.DataFrame) -> pd.DataFrame:
    """Map perplexity columns to ``1 / log(ppl)``.

    Perplexity is unbounded above and lower-is-better, which is incompatible
    with both the bounded-metric assumption of the law and the accuracy tasks
    it is averaged with. ``1 / log(ppl)`` is bounded in ``(0, 1)`` for
    ``ppl > e`` and higher-is-better, so the transformed column can be pooled
    with accuracies directly.
    """
    df = df.copy()
    for task in PERPLEXITY_TASKS:
        if task not in df.columns:
            continue

        # A perplexity of 0 (or anything <= 1) is not a measurement -- the raw
        # dumps use 0 to mean "not evaluated". Mapping it through 1/log() would
        # silently produce a near-zero score and drag down every aggregate the
        # column feeds. Treat it as missing instead, so the family means skip
        # it rather than averaging in a fabricated floor.
        missing = df[task] <= 1
        if missing.any():
            warnings.warn(
                f"{task}: {int(missing.sum())} row(s) have perplexity <= 1, "
                "which is not a valid measurement; treating them as missing.",
                RuntimeWarning,
            )
            df.loc[missing, task] = np.nan

        with np.errstate(divide="ignore", invalid="ignore"):
            df[task] = 1.0 / np.log(df[task])
        df[task] = df[task].replace([np.inf, -np.inf], np.nan)
    return df


def clip_scores(df: pd.DataFrame, lower: float = EPS, upper: float | None = None):
    """Clip float columns into a strictly positive range.

    A fully collapsed model scores 0, and ``log(0)`` is undefined, so scores are
    floored at ``EPS``. Passing ``upper`` additionally caps them, which is used
    after the baseline join to keep normalised ratios inside ``(0, 1)``.
    """
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == float:
            ceiling = df[col].max() if upper is None else upper
            df[col] = df[col].clip(lower, ceiling)
    return df


def add_task_groups(
    df: pd.DataFrame, average_tasks: list[str] | None = None
) -> pd.DataFrame:
    """Add the family aggregates and the overall ``Average``.

    A family score is the mean of whichever of its member tasks are present, so
    a sweep that omits a task (for example the MoE sweep, which has no
    HellaSwag) still yields a comparable family score. ``Average`` is the mean
    over individual tasks rather than over the three family scores.

    ``average_tasks`` selects which tasks enter the average; see
    :data:`~pruning_laws.config.AVERAGE_TASKS_FULL` and
    :data:`~pruning_laws.config.AVERAGE_TASKS_REDUCED`.
    """
    df = df.copy()
    average_tasks = list(average_tasks) if average_tasks is not None else list(AVERAGE_TASKS)

    for group, members in TASK_GROUPS.items():
        present = [t for t in members if t in df.columns]
        if present:
            df[group] = df[present].mean(axis=1)
        else:
            warnings.warn(f"No columns found for task group {group!r}", RuntimeWarning)

    present_avg = [t for t in average_tasks if t in df.columns]
    if not present_avg:
        raise ValueError("None of the requested average_tasks are present")
    df["Average"] = df[present_avg].mean(axis=1)
    return df


def smooth_depth_pruning(
    df: pd.DataFrame,
    tasks: list[str],
    method: str = "DepthPruning",
    step: float = 0.1,
    jump_threshold: float = 0.1,
) -> pd.DataFrame:
    """Carry the previous ratio forward across discontinuities in depth pruning.

    Layer-collapse pruners such as LaCo operate on a merge schedule that is
    discontinuous in the pruning ratio: the plan changes abruptly as ``r``
    crosses a block boundary, so the realised score can jump upward or stay
    exactly flat between adjacent ratios rather than decaying monotonically.

    This step replaces the score at ratio ``r`` with the score at ``r - step``
    whenever the difference is exactly zero (the pruner produced the same
    network) or at least ``jump_threshold`` (the merge plan jumped). It is
    applied only to depth pruning, and only to the task columns.

    It is required to reproduce the published depth-pruning coefficients. It is
    also a real modelling choice with a visible effect on those coefficients,
    so it is exposed as an explicit, optional step rather than buried in the
    loader. Set ``smooth_depth=False`` in :func:`load_results` to skip it.
    """
    if "method" not in df.columns:
        return df

    is_target = df["method"] == method
    if not is_target.any():
        return df

    other = df[~is_target].reset_index(drop=True)
    target = df[is_target].reset_index(drop=True)

    group_cols = [c for c in ("model", "finetune_size") if c in target.columns]

    for _, idx in target.groupby(group_cols, dropna=False).groups.items():
        block = target.loc[idx].sort_values("compression_ratio")
        positions = block.index.tolist()
        for prev_pos, pos in zip(positions, positions[1:]):
            gap = (
                target.at[pos, "compression_ratio"]
                - target.at[prev_pos, "compression_ratio"]
            )
            if not np.isclose(gap, step):
                continue  # non-adjacent ratios: nothing to carry forward from
            for task in tasks:
                if task not in target.columns:
                    continue
                diff = target.at[pos, task] - target.at[prev_pos, task]
                if diff == 0 or diff >= jump_threshold:
                    target.at[pos, task] = target.at[prev_pos, task]

    return pd.concat([other, target], axis=0).reset_index(drop=True)


def attach_baselines(df: pd.DataFrame, tasks: list[str]) -> pd.DataFrame:
    """Join each pruned row to its model's unpruned score as ``<task>_base``.

    Rows with ``method == 'base'`` supply the baselines and are dropped from the
    result: the law is fitted on pruned points only.
    """
    base = df[df["method"] == "base"][["model"] + tasks]
    if base.empty:
        raise ValueError(
            "No rows with method == 'base'; cannot determine unpruned baselines."
        )
    duplicated = base["model"].duplicated().sum()
    if duplicated:
        raise ValueError(f"{duplicated} model(s) have more than one baseline row.")

    base = base.rename(columns={t: f"{t}_base" for t in tasks})
    pruned = df[df["method"] != "base"]
    merged = pd.merge(pruned, base, on="model", how="inner")

    missing = set(pruned["model"]) - set(base["model"])
    if missing:
        warnings.warn(
            f"Dropped models with no baseline row: {sorted(missing)}", RuntimeWarning
        )
    return merged.reset_index(drop=True)


# --------------------------------------------------------------------------
# Top-level loaders
# --------------------------------------------------------------------------


def load_results(
    path: str | Path | None = None,
    models: list[str] | None = None,
    methods: list[str] | None = None,
    tasks: list[str] | None = None,
    ratios: "tuple[float, ...] | None" = DEFAULT_RATIO_GRID,
    average_tasks: list[str] | None = None,
    smooth_depth: bool = True,
) -> pd.DataFrame:
    """Load and preprocess a pruning sweep into a fit-ready dataframe.

    Parameters
    ----------
    path
        CSV of evaluation results. Defaults to ``data/all_results.csv``.
    models, methods
        Restrict to these cohorts. ``None`` keeps everything present.
    tasks
        Task columns to carry through. Defaults to
        ``["QA", "Reasoning", "Language", "Average"]``.
    ratios
        Pruning ratios to keep. Defaults to the paper's 10%-90% decile grid.
        ``None`` keeps every ratio present, including the r = 0.95 / 0.99
        extreme-pruning points, which materially change the fit; see
        :data:`~pruning_laws.config.DEFAULT_RATIO_GRID`.
    average_tasks
        Which individual tasks enter the ``Average`` column. Defaults to all
        eight; pass ``AVERAGE_TASKS_REDUCED`` for the six-task definition used
        in Table 2c.
    smooth_depth
        Apply :func:`smooth_depth_pruning`. Required to reproduce the published
        depth-pruning coefficients.

    Returns
    -------
    pandas.DataFrame
        One row per ``(model, method, ratio)``, with a column per task and a
        matching ``<task>_base`` column. Baseline rows are removed.
    """
    path = Path(path) if path is not None else DATA_DIR / "all_results.csv"
    tasks = list(tasks) if tasks is not None else ["QA", "Reasoning", "Language", "Average"]

    df = pd.read_csv(path)
    df = canonicalise_names(df)
    df = normalise_perplexity(df)
    df = clip_scores(df)
    df = add_task_groups(df, average_tasks=average_tasks)

    if "finetune_size" not in df.columns:
        df["finetune_size"] = 0

    if methods is not None:
        keep = set(methods) | {"base"}
        df = df[df["method"].isin(keep)].reset_index(drop=True)
    if models is not None:
        df = df[df["model"].isin(models)].reset_index(drop=True)
    if ratios is not None:
        keep_ratio = df["compression_ratio"].round(3).isin(
            [round(r, 3) for r in ratios]
        )
        df = df[keep_ratio | (df["method"] == "base")].reset_index(drop=True)

    if smooth_depth:
        df = smooth_depth_pruning(df, tasks=tasks)

    df = attach_baselines(df, tasks)
    df = clip_scores(df, lower=EPS, upper=1 - EPS)

    keep_cols = ["model", "method", "compression_ratio", "finetune_size"]
    keep_cols += tasks + [f"{t}_base" for t in tasks]
    return df[keep_cols]


def load_baseline_methods(path: str | Path | None = None) -> pd.DataFrame:
    """Load published numbers for pruners not run in-house.

    These are the out-of-distribution methods (LLM Pruner, SlimGPT, SVD-LLM,
    PruneNet), transcribed from their respective papers. They cover reasoning
    tasks only, at whatever ratios each paper reports.
    """
    path = Path(path) if path is not None else DATA_DIR / "baseline_methods.csv"
    df = pd.read_csv(path)
    df.columns = [c.strip().lstrip("﻿") for c in df.columns]
    df = canonicalise_names(df)

    members = [t for t in TASK_GROUPS["Reasoning"] if t in df.columns]
    df["Reasoning"] = df[members].mean(axis=1)

    if "finetune_size" not in df.columns:
        df["finetune_size"] = 0

    return attach_baselines(df, ["Reasoning"])


def load_runtime(
    path: str | Path | None = None,
    models: list[str] | None = None,
) -> pd.DataFrame:
    """Load measured inference runtimes, normalised against the unpruned model.

    Returns both conventions: ``runtime_ratio`` is pruned/base, so below 1 means
    faster and it is what the speedup law is fitted on; ``speedup`` is its
    reciprocal, so above 1 means faster and it is what the figures plot.
    """
    path = Path(path) if path is not None else DATA_DIR / "runtime.csv"
    df = pd.read_csv(path)
    df = canonicalise_names(df)

    # The raw file repeats rows verbatim, because two method spellings
    # canonicalise to the same name. Left alone, duplicated base rows fan out
    # through the join and silently double every observation, which inflates
    # the F statistic and halves the standard errors.
    df = df.drop_duplicates(subset=["model", "method", "compression_ratio", "runtime"])

    base = (
        df[df["method"] == "base"]
        .groupby("model", as_index=False)["runtime"]
        .mean()
        .rename(columns={"runtime": "runtime_base"})
    )
    df = pd.merge(df[df["method"] != "base"], base, on="model", how="inner")

    df["runtime_ratio"] = df["runtime"] / df["runtime_base"]
    df["speedup"] = 1.0 / df["runtime_ratio"]

    if models is not None:
        df = df[df["model"].isin(models)].reset_index(drop=True)

    return df[
        ["model", "method", "compression_ratio", "runtime", "runtime_ratio", "speedup"]
    ].reset_index(drop=True)
