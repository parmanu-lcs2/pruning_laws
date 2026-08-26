"""Held-out evaluation protocols for a fitted pruning law.

Four protocols are used in the paper, differing only in how the data is split:

``ratiowise``
    Leave-one-ratio-out. Measures interpolation.
``extrapolation``
    Rolling forward split: train on ratios below a cut, test at or above it,
    for every cut. Measures how far the law can be pushed past the ratios it
    has seen, which is the practitioner-facing question.
``modelwise``
    Leave-one-model-out, and the in-distribution / out-of-distribution variant
    that controls whether a same-family model was in the training split.
``methodwise``
    Leave-one-pruner-out.

All of them report RMSE in score space, so the numbers are directly comparable
with the reported performance metrics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import EXTRAPOLATION_MAX_RATIO, EXTRAPOLATION_MIN_RATIO
from .law import fit_law, predict, rmse

__all__ = [
    "FitFrame",
    "to_fit_frame",
    "ratiowise_cv",
    "extrapolation_curve",
    "modelwise_cv",
    "transfer_error",
    "methodwise_cv",
    "cross_task_error",
]


#: Columns a fit-ready frame must expose. ``y`` is the pruned score, ``x`` the
#: corresponding unpruned baseline.
FitFrame = pd.DataFrame


def to_fit_frame(df: pd.DataFrame, task: str) -> FitFrame:
    """Reshape a results frame into the ``x`` / ``y`` form the splitters expect."""
    if task not in df.columns or f"{task}_base" not in df.columns:
        raise KeyError(f"task {task!r} (or its _base column) not in dataframe")
    out = df.rename(columns={task: "y", f"{task}_base": "x"})
    keep = [c for c in ("model", "method", "compression_ratio", "x", "y") if c in out]
    return out[keep].reset_index(drop=True)


def _fit_predict_error(train: FitFrame, test: FitFrame, robust: bool = False) -> float:
    """Fit on ``train``, score on ``test``, return RMSE. NaN if the split is degenerate."""
    if len(train) < 3 or len(test) == 0:
        return float("nan")
    if train["compression_ratio"].nunique() < 2:
        # A single distinct ratio cannot identify both alpha and P0.
        return float("nan")
    law = fit_law(train["y"], train["x"], train["compression_ratio"], robust=robust)
    predicted = predict(test["x"], test["compression_ratio"], law.alpha, law.p0)
    return rmse(test["y"], predicted)


def ratiowise_cv(df: FitFrame, robust: bool = False) -> float:
    """Mean leave-one-ratio-out RMSE."""
    errors = []
    for ratio in sorted(df["compression_ratio"].unique()):
        train = df[df["compression_ratio"] != ratio]
        test = df[df["compression_ratio"] == ratio]
        errors.append(_fit_predict_error(train, test, robust))
    return float(np.nanmean(errors)) if errors else float("nan")


def extrapolation_curve(
    df: FitFrame,
    min_ratio: float = EXTRAPOLATION_MIN_RATIO,
    max_ratio: float = EXTRAPOLATION_MAX_RATIO,
    robust: bool = False,
) -> list[float]:
    """RMSE at each rolling forward split, ordered by cut ratio.

    For a cut ``c``, the law is fitted on ratios ``< c`` and tested on ratios
    ``>= c``. Errors typically fall as ``c`` rises and the training window
    widens; the paper reports the mean of this curve as "Test Error".
    """
    errors = []
    for cut in sorted(df["compression_ratio"].unique()):
        if not (min_ratio < cut <= max_ratio):
            continue
        train = df[df["compression_ratio"] < cut]
        test = df[df["compression_ratio"] >= cut]
        errors.append(_fit_predict_error(train, test, robust))
    return errors


def extrapolation_error(df: FitFrame, **kwargs) -> float:
    """Mean of :func:`extrapolation_curve`."""
    curve = extrapolation_curve(df, **kwargs)
    return float(np.nanmean(curve)) if curve else float("nan")


def modelwise_cv(df: FitFrame, robust: bool = False) -> float:
    """Mean leave-one-model-out RMSE."""
    if "model" not in df.columns:
        raise KeyError("modelwise_cv needs a 'model' column")
    errors = []
    for model in df["model"].unique():
        train = df[df["model"] != model]
        test = df[df["model"] == model]
        errors.append(_fit_predict_error(train, test, robust))
    return float(np.nanmean(errors)) if errors else float("nan")


def transfer_error(
    df: FitFrame,
    test_model: str,
    train_models: list[str],
    robust: bool = False,
) -> float:
    """RMSE when fitting on ``train_models`` and testing on ``test_model``.

    Used for the in-distribution vs out-of-distribution comparison: pass
    same-family models to get the ID number, other-family models for the OOD
    number.
    """
    train = df[df["model"].isin(train_models)]
    test = df[df["model"] == test_model]
    return _fit_predict_error(train, test, robust)


def methodwise_cv(df: FitFrame, method: str, robust: bool = False) -> float:
    """RMSE when the named pruner is held out of the training split."""
    if "method" not in df.columns:
        raise KeyError("methodwise_cv needs a 'method' column")
    train = df[df["method"] != method]
    test = df[df["method"] == method]
    return _fit_predict_error(train, test, robust)


def cross_task_error(
    df: pd.DataFrame,
    held_out_task: str,
    train_tasks: list[str],
    robust: bool = False,
) -> float:
    """RMSE when a task is predicted from a law fitted on the other tasks.

    Tests whether the coefficients carry across task families, which is a
    stronger claim than carrying across models within a task.
    """
    group_cols = [c for c in ("compression_ratio", "finetune_size") if c in df.columns]
    all_tasks = list(train_tasks) + [held_out_task]
    value_cols = all_tasks + [f"{t}_base" for t in all_tasks]
    pooled = df.groupby(group_cols)[value_cols].mean().reset_index()

    train = pd.concat(
        [
            pd.DataFrame(
                {
                    "compression_ratio": pooled["compression_ratio"],
                    "y": pooled[t],
                    "x": pooled[f"{t}_base"],
                }
            )
            for t in train_tasks
        ],
        ignore_index=True,
    )
    test = pd.DataFrame(
        {
            "compression_ratio": pooled["compression_ratio"],
            "y": pooled[held_out_task],
            "x": pooled[f"{held_out_task}_base"],
        }
    )
    return _fit_predict_error(train, test, robust)
