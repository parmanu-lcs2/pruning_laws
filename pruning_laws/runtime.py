"""Speedup laws for inference runtime.

The speedup law has the same power-law shape as the performance law but no
baseline term, because runtime is already expressed relative to the unpruned
model:

.. math::

    T(r) = T_0 (1 - r)^{\\alpha}

where :math:`T` is runtime relative to the base model, so smaller is faster and
a positive :math:`\\alpha` means pruning speeds the model up. Speedup is the
reciprocal, :math:`S = 1/T`. Fitted, like the performance law, as a linear
regression of ``log T`` on ``log(1 - r)``.

Two cautions apply to the numbers this module produces.

Hardware conditionality
    Speedup is a property of the pruned network *and* the kernel that executes
    it. Depth and width pruning yield dense smaller sub-networks and realise
    their gains on any standard accelerator. Unstructured pruning does not:
    fine-grained sparsity is not exploited by conventional dense kernels, so
    its near-flat exponent reflects the backend these measurements were taken
    on, not the sparsity itself. The performance law is hardware-independent;
    this one is not.

Coverage
    Only the five models in ``RUNTIME_MEASURED_MODELS`` were timed. Curves for
    the other five models in the paper's figures were derived by proxy and are
    not reproduced here; see ``data/README.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .config import RUNTIME_EXTRAPOLATION_MIN_RATIO, EXTRAPOLATION_MAX_RATIO
from .law import rmse

__all__ = [
    "RuntimeLaw",
    "fit_runtime_law",
    "predict_runtime",
    "predict_speedup",
    "fit_runtime_levels",
]


@dataclass(frozen=True)
class RuntimeLaw:
    """A fitted speedup law and its goodness-of-fit statistics."""

    alpha: float
    t0: float
    alpha_stderr: float
    t0_stderr: float
    adj_r2: float
    f_statistic: float
    train_rmse: float
    n_obs: int

    @property
    def s0(self) -> float:
        """Intercept in speedup rather than runtime terms."""
        return 1.0 / self.t0

    def __str__(self) -> str:  # pragma: no cover - presentation only
        return (
            f"T = {self.t0:.3f} * (1-r)^{self.alpha:.3f}  "
            f"[adj R2={self.adj_r2:.2f}, n={self.n_obs}]"
        )


def predict_runtime(ratios, alpha: float, t0: float) -> np.ndarray:
    """Evaluate ``T = T0 * (1 - r)^alpha``, in units of base-model runtime."""
    retention = 1.0 - np.asarray(ratios, dtype=float)
    return t0 * retention**alpha


def predict_speedup(ratios, alpha: float, t0: float) -> np.ndarray:
    """Evaluate the speedup ``S = 1 / T``."""
    return 1.0 / predict_runtime(ratios, alpha, t0)


def fit_runtime_law(runtime_ratios, ratios) -> RuntimeLaw:
    """Fit ``log T = alpha log(1 - r) + log T0`` by OLS.

    ``runtime_ratios`` are runtimes relative to the unpruned model, i.e. the
    ``runtime_ratio`` column of :func:`pruning_laws.data.load_runtime`.
    """
    runtime_ratios = np.asarray(runtime_ratios, dtype=float)
    ratios = np.asarray(ratios, dtype=float)

    if len(runtime_ratios) < 3:
        raise ValueError(f"Need at least 3 observations, got {len(runtime_ratios)}")
    if np.any(runtime_ratios <= 0):
        raise ValueError("Runtime ratios must be positive")

    retention = 1.0 - ratios
    design = np.column_stack([np.log(retention), np.ones_like(retention)])
    result = sm.OLS(np.log(runtime_ratios), design).fit()

    alpha = float(result.params[0])
    t0 = float(np.exp(result.params[1]))

    return RuntimeLaw(
        alpha=alpha,
        t0=t0,
        alpha_stderr=float(result.bse[0]),
        t0_stderr=float(t0 * result.bse[1]),
        adj_r2=float(result.rsquared_adj),
        f_statistic=float(result.fvalue),
        train_rmse=rmse(runtime_ratios, predict_runtime(ratios, alpha, t0)),
        n_obs=int(len(runtime_ratios)),
    )


def _extrapolation_curve(df: pd.DataFrame) -> list[float]:
    """Rolling forward-split RMSE for the speedup law."""
    errors = []
    for cut in sorted(df["compression_ratio"].unique()):
        if not (RUNTIME_EXTRAPOLATION_MIN_RATIO < cut <= EXTRAPOLATION_MAX_RATIO):
            continue
        train = df[df["compression_ratio"] < cut]
        test = df[df["compression_ratio"] >= cut]
        if len(train) < 3 or test.empty:
            continue
        if train["compression_ratio"].nunique() < 2:
            continue
        law = fit_runtime_law(train["runtime_ratio"], train["compression_ratio"])
        predicted = predict_runtime(test["compression_ratio"], law.alpha, law.t0)
        errors.append(rmse(test["runtime_ratio"], predicted))
    return errors


def fit_runtime_levels(df: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Fit speedup laws for every group in ``by``.

    Pass ``["method"]`` for the method-level table, ``["method", "model"]`` for
    the per-model breakdown.
    """
    by = list(by) if by else ["method"]
    rows = []

    for key, group in df.groupby(by, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        # Fitted on the raw observations, not on per-ratio means: averaging
        # first would discard the model-to-model spread that the adjusted R2 of
        # a pooled fit is meant to reflect.
        if len(group) < 3:
            continue

        law = fit_runtime_law(group["runtime_ratio"], group["compression_ratio"])
        curve = _extrapolation_curve(group)

        row = {col.capitalize(): value for col, value in zip(by, key)}
        row.update(
            {
                "alpha": law.alpha,
                "alpha_stderr": law.alpha_stderr,
                "T0": law.t0,
                "T0_stderr": law.t0_stderr,
                "S0": law.s0,
                "adj_R2": law.adj_r2,
                "F_statistic": law.f_statistic,
                "train_rmse": law.train_rmse,
                "extrapolation_rmse": float(np.mean(curve)) if curve else float("nan"),
                "n_obs": law.n_obs,
            }
        )
        rows.append(row)

    return pd.DataFrame(rows)
