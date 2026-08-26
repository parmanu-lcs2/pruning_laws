"""Transferring a fitted law to unseen models and unseen pruners.

Two protocols, both starting from coefficients fitted elsewhere:

zero-shot
    Reuse ``(alpha, P0)`` as-is. Costs nothing.
one-shot
    Reuse ``alpha``, re-estimate ``P0`` from a single pruning run at the lowest
    available ratio. Costs one evaluation.

One-shot is not uniformly better. It narrows the gap when the calibration ratio
is representative of the regime being predicted and widens it when the
calibration point is unrepresentative; the paper reports both outcomes.
"""

from __future__ import annotations

import pandas as pd

from .config import MODEL_FAMILIES
from .evaluation import to_fit_frame, transfer_error
from .law import fit_law, one_shot_calibrate, predict, rmse

__all__ = [
    "family_transfer_table",
    "method_transfer_table",
    "zero_shot_error",
    "one_shot_error",
]


def _family_of(model: str) -> str | None:
    for family, members in MODEL_FAMILIES.items():
        if model in members:
            return family
    return None


def family_transfer_table(
    df: pd.DataFrame,
    tasks: list[str] | None = None,
) -> pd.DataFrame:
    """In-distribution vs out-of-distribution transfer across model families.

    For each held-out model, the law is fitted twice: once on the *other*
    members of its own family (in-distribution) and once on a different family
    entirely (out-of-distribution). The gap between the two errors is the
    quantity plotted in Figure 4.
    """
    tasks = list(tasks) if tasks is not None else ["QA", "Reasoning", "Language", "Average"]
    rows = []

    for task in tasks:
        frame = to_fit_frame(
            df.groupby(["model", "compression_ratio"])[
                tasks + [f"{t}_base" for t in tasks]
            ]
            .mean()
            .reset_index(),
            task,
        )

        for model in frame["model"].unique():
            family = _family_of(model)
            if family is None:
                continue

            same = [m for m in MODEL_FAMILIES[family] if m != model]
            other = [
                m
                for fam, members in MODEL_FAMILIES.items()
                if fam != family
                for m in members
            ]
            if not same or not other:
                continue

            rows.append(
                {
                    "Task": task,
                    "Model": model,
                    "Family": family,
                    "id_rmse": transfer_error(frame, model, same),
                    "ood_rmse": transfer_error(frame, model, other),
                }
            )

    out = pd.DataFrame(rows)
    if not out.empty:
        out["reduction"] = 1 - out["id_rmse"] / out["ood_rmse"]
    return out


def zero_shot_error(
    alpha: float, p0: float, test: pd.DataFrame, task: str = "Reasoning"
) -> float:
    """RMSE of transferred coefficients applied without any recalibration."""
    predicted = predict(test[f"{task}_base"], test["compression_ratio"], alpha, p0)
    return rmse(test[task], predicted)


def one_shot_error(
    alpha: float, test: pd.DataFrame, task: str = "Reasoning"
) -> float:
    """RMSE after re-estimating ``P0`` from the lowest-ratio point.

    The calibration point is included in the evaluation set, matching the
    paper's protocol: it is a point the practitioner has already paid for, so
    it is not held out.
    """
    calib_ratio = test["compression_ratio"].min()
    calib = test[test["compression_ratio"] == calib_ratio].iloc[0]
    p0_hat = one_shot_calibrate(
        alpha=alpha,
        observed_score=calib[task],
        base_score=calib[f"{task}_base"],
        ratio=calib_ratio,
    )
    predicted = predict(test[f"{task}_base"], test["compression_ratio"], alpha, p0_hat)
    return rmse(test[task], predicted), p0_hat


def method_transfer_table(
    df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    task: str = "Reasoning",
    source_models: str = "LLaMA",
) -> pd.DataFrame:
    """Zero-shot and one-shot transfer to pruners never used in fitting.

    The source law is fitted on our own sweep for the matching structural
    family (depth-pruning coefficients transfer to depth pruners, width to
    width), restricted to models from ``source_models`` so that the model
    family is held roughly constant. The targets are published numbers for
    LLM Pruner, SlimGPT, SVD-LLM and PruneNet.

    Reproduces Table 3.
    """
    #: Which of our fitted families each unseen pruner is transferred from.
    target_methods = {
        "DepthPruning": ["LLM Pruner", "SlimGPT"],
        "WidthPruning": ["SVD-LLM", "PruneNet"],
    }

    rows = []
    for source_method, targets in target_methods.items():
        source = df[
            (df["method"] == source_method)
            & (df["model"].str.contains(source_models, case=False))
        ]
        pooled = (
            source.groupby(["model", "compression_ratio"])[[task, f"{task}_base"]]
            .mean()
            .reset_index()
        )
        if len(pooled) < 3:
            continue

        law = fit_law(pooled[task], pooled[f"{task}_base"], pooled["compression_ratio"])

        for target in targets:
            test = (
                baseline_df[baseline_df["method"] == target]
                .groupby(["model", "compression_ratio"])[[task, f"{task}_base"]]
                .mean()
                .reset_index()
            )
            if test.empty:
                continue

            zero = zero_shot_error(law.alpha, law.p0, test, task)
            one, p0_hat = one_shot_error(law.alpha, test, task)

            rows.append(
                {
                    "Family": "Depth" if source_method == "DepthPruning" else "Width",
                    "Pruner": target,
                    "source_alpha": law.alpha,
                    "source_P0": law.p0,
                    "calibrated_P0": p0_hat,
                    "zero_shot_rmse": zero,
                    "one_shot_rmse": one,
                    "n_test_points": len(test),
                }
            )

    return pd.DataFrame(rows)
