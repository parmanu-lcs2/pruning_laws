"""Fitting the law at each level of aggregation.

The paper reports four levels, which differ in what is pooled before fitting:

===================  ==========================================================
Level                Pooled over
===================  ==========================================================
task                 all models and all pruners
method-task          all models, one pruner
model-task           all pruners, one model
method-model-task    nothing; one pruner and one model
===================  ==========================================================

Each level is fitted per task, and each fit is accompanied by held-out errors
from :mod:`pruning_laws.evaluation`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import TASK_LIST
from .evaluation import (
    extrapolation_curve,
    modelwise_cv,
    ratiowise_cv,
    to_fit_frame,
)
from .law import fit_law

__all__ = [
    "fit_at_level",
    "fit_task_level",
    "fit_method_task_level",
    "fit_model_task_level",
    "fit_method_model_task_level",
]


def _pool(df: pd.DataFrame, tasks: list[str]) -> pd.DataFrame:
    """Average duplicate ``(model, ratio)`` cells before fitting.

    Without this, a model evaluated under three pruners contributes three
    points at each ratio and is implicitly weighted three times as heavily as
    one evaluated under a single pruner.
    """
    group_cols = [
        c for c in ("model", "compression_ratio", "finetune_size") if c in df.columns
    ]
    value_cols = tasks + [f"{t}_base" for t in tasks]
    return df.groupby(group_cols)[value_cols].mean().reset_index()


def _row(
    df: pd.DataFrame,
    task: str,
    tasks: list[str],
    include_modelwise: bool,
    robust: bool,
) -> dict:
    """Fit one cell and assemble its statistics."""
    pooled = _pool(df, tasks)
    law = fit_law(
        pooled[task],
        pooled[f"{task}_base"],
        pooled["compression_ratio"],
        robust=robust,
    )

    frame = to_fit_frame(pooled, task)
    curve = extrapolation_curve(frame)

    row = {
        "Task": task,
        "alpha": law.alpha,
        "alpha_stderr": law.alpha_stderr,
        "alpha_pvalue": law.alpha_pvalue,
        "P0": law.p0,
        "P0_stderr": law.p0_stderr,
        "P0_pvalue": law.p0_pvalue,
        "adj_R2": law.adj_r2,
        "F_statistic": law.f_statistic,
        "train_rmse": law.train_rmse,
        "ratiowise_cv_rmse": ratiowise_cv(frame),
        "extrapolation_rmse": float(np.nanmean(curve)) if curve else float("nan"),
        "extrapolation_curve": curve,
        "n_obs": law.n_obs,
    }
    if include_modelwise and frame["model"].nunique() > 1:
        row["modelwise_cv_rmse"] = modelwise_cv(frame)
    return row


def fit_at_level(
    df: pd.DataFrame,
    by: list[str] | None = None,
    tasks: list[str] | None = None,
    robust: bool = False,
    min_obs: int = 3,
) -> pd.DataFrame:
    """Fit the law for every ``(group, task)`` cell.

    Parameters
    ----------
    df
        Preprocessed results from :func:`pruning_laws.data.load_results`.
    by
        Grouping columns, e.g. ``["method"]`` or ``["method", "model"]``.
        ``None`` or ``[]`` pools everything into a single task-level fit.
    tasks
        Tasks to fit. Defaults to the four reported in the paper.
    robust
        Use Huber regression instead of OLS.
    min_obs
        Skip cells with fewer than this many pooled observations, rather than
        emitting an under-determined fit.

    Returns
    -------
    pandas.DataFrame
        One row per ``(group, task)``.
    """
    tasks = list(tasks) if tasks is not None else list(TASK_LIST)
    by = list(by) if by else []

    include_modelwise = "model" not in by
    rows = []

    if not by:
        for task in tasks:
            rows.append(_row(df, task, tasks, include_modelwise, robust))
        return pd.DataFrame(rows)

    for key, group in df.groupby(by, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        for task in tasks:
            if len(_pool(group, tasks)) < min_obs:
                continue
            row = _row(group, task, tasks, include_modelwise, robust)
            for col, value in zip(by, key):
                row[col.capitalize() if col in ("model", "method") else col] = value
            rows.append(row)

    out = pd.DataFrame(rows)
    lead = [c.capitalize() if c in ("model", "method") else c for c in by] + ["Task"]
    return out[lead + [c for c in out.columns if c not in lead]]


def fit_task_level(df, **kwargs) -> pd.DataFrame:
    """Table 2a: one law per task, pooled over models and pruners."""
    return fit_at_level(df, by=None, **kwargs)


def fit_method_task_level(df, **kwargs) -> pd.DataFrame:
    """Table 2b: one law per pruner and task, pooled over models."""
    return fit_at_level(df, by=["method"], **kwargs)


def fit_model_task_level(df, **kwargs) -> pd.DataFrame:
    """Table 2c: one law per model and task, pooled over pruners."""
    return fit_at_level(df, by=["model"], **kwargs)


def fit_method_model_task_level(df, **kwargs) -> pd.DataFrame:
    """Fully disaggregated: one law per pruner, model and task."""
    return fit_at_level(df, by=["method", "model"], **kwargs)
