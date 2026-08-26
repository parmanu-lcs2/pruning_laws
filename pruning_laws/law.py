"""The pruning law itself: fitting, prediction and one-shot calibration.

The law relates the performance of a pruned model to that of its unpruned
counterpart through the retention ratio :math:`1 - r`:

.. math::

    \\mathcal{L}(\\mathcal{L}_0, r) = \\mathcal{L}_0 \\, P_0 \\, (1 - r)^{\\alpha}

Taking logarithms makes this linear, which is what the fit actually solves:

.. math::

    \\log \\frac{\\mathcal{L}}{\\mathcal{L}_0}
        = \\alpha \\log (1 - r) + \\log P_0

so :math:`\\alpha` is the slope on :math:`\\log(1-r)` and :math:`\\log P_0` the
intercept. Both are estimated by ordinary least squares.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Sequence

import numpy as np
import statsmodels.api as sm

from .config import EPS

__all__ = ["PruningLaw", "fit_law", "predict", "rmse", "one_shot_calibrate"]


def rmse(observed: Sequence[float], predicted: Sequence[float]) -> float:
    """Root mean squared error between observed and predicted scores.

    Note on naming: the original analysis notebooks call this
    ``updated_mean_absolute_percentage_error``, but the body computes RMSE. The
    published "Test Error" columns are therefore RMSE, and this function
    reproduces them. The misleading name is not carried over.
    """
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return float(np.sqrt(np.mean((observed - predicted) ** 2)))


def _design_matrix(ratios: Sequence[float]) -> np.ndarray:
    """Build ``[log(1 - r), 1]`` for a vector of pruning ratios.

    The intercept column is appended second so that ``params[0]`` is alpha and
    ``params[1]`` is ``log P0``, matching the column order used throughout.
    """
    retention = 1.0 - np.asarray(ratios, dtype=float)
    if np.any(retention <= 0):
        raise ValueError(
            "Pruning ratios must be strictly below 1.0; "
            "log(1 - r) is undefined at full pruning."
        )
    log_retention = np.log(retention)
    return np.column_stack([log_retention, np.ones_like(log_retention)])


def _log_ratio(scores: Sequence[float], base_scores: Sequence[float]) -> np.ndarray:
    """Regression target ``log(L / L0)``."""
    scores = np.asarray(scores, dtype=float)
    base_scores = np.asarray(base_scores, dtype=float)
    if np.any(scores <= 0) or np.any(base_scores <= 0):
        raise ValueError(
            "Scores must be positive before the log transform; "
            "clip them with data.clip_scores() first."
        )
    return np.log(scores / base_scores)


@dataclass(frozen=True)
class PruningLaw:
    """A fitted law together with its goodness-of-fit statistics.

    Attributes
    ----------
    alpha
        Decay exponent. Larger means faster degradation with pruning.
    p0
        Bias term. Values above 1 indicate a cliff-like curve that the power
        law fits by extrapolating an intercept above the true baseline, rather
        than a model that genuinely improves under pruning.
    alpha_stderr, p0_stderr
        Standard errors. ``p0_stderr`` is delta-method transformed from the
        standard error of the log-intercept, because ``P0 = exp(intercept)``.
        The notebooks report the untransformed log-scale error; that is
        indistinguishable from the correct value when ``P0`` is near 1 but is
        wrong by a factor of ``P0`` in general.
    adj_r2, f_statistic
        Adjusted coefficient of determination and F statistic of the log-space
        regression.
    train_rmse
        In-sample RMSE, computed in score space rather than log space.
    n_obs
        Number of ``(model, ratio)`` observations behind the fit.
    """

    alpha: float
    p0: float
    alpha_stderr: float
    p0_stderr: float
    alpha_pvalue: float
    p0_pvalue: float
    adj_r2: float
    f_statistic: float
    train_rmse: float
    n_obs: int

    def predict(self, base_scores, ratios):
        """Predicted post-pruning scores at the given ratios."""
        return predict(base_scores, ratios, self.alpha, self.p0)

    def as_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:  # pragma: no cover - presentation only
        return (
            f"L = L0 * {self.p0:.3f} * (1-r)^{self.alpha:.3f}  "
            f"[adj R2={self.adj_r2:.2f}, F={self.f_statistic:.1f}, n={self.n_obs}]"
        )


def predict(base_scores, ratios, alpha: float, p0: float) -> np.ndarray:
    """Evaluate ``L = L0 * P0 * (1 - r)^alpha``.

    The multiplicative factor is clipped to ``[0, 1]``: the law describes
    degradation, so a prediction above the unpruned baseline is treated as
    saturation at the baseline rather than propagated.
    """
    base_scores = np.asarray(base_scores, dtype=float)
    retention = 1.0 - np.asarray(ratios, dtype=float)
    factor = np.clip(p0 * retention**alpha, 0.0, 1.0)
    return base_scores * factor


def fit_law(scores, base_scores, ratios, robust: bool = False) -> PruningLaw:
    """Fit the pruning law by OLS in log space.

    Parameters
    ----------
    scores
        Post-pruning performance ``L``, strictly positive.
    base_scores
        Unpruned performance ``L0`` of the corresponding model and task.
    ratios
        Pruning ratios ``r`` in ``[0, 1)``.
    robust
        Fit with Huber's T norm instead of OLS. The paper reports OLS; the
        robust variant is provided because the notebooks compared against it
        and found the difference marginal.

    Returns
    -------
    PruningLaw
    """
    scores = np.asarray(scores, dtype=float)
    base_scores = np.asarray(base_scores, dtype=float)
    ratios = np.asarray(ratios, dtype=float)

    if not (len(scores) == len(base_scores) == len(ratios)):
        raise ValueError("scores, base_scores and ratios must be the same length")
    if len(scores) < 3:
        raise ValueError(
            f"Need at least 3 observations to fit a 2-parameter law, got {len(scores)}"
        )

    design = _design_matrix(ratios)
    target = _log_ratio(scores, base_scores)

    if robust:
        model = sm.RLM(target, design, M=sm.robust.norms.HuberT())
        result = model.fit()
        adj_r2 = float("nan")
        f_statistic = float("nan")
    else:
        model = sm.OLS(target, design)
        result = model.fit()
        # A cell whose target is constant has zero total sum of squares, so
        # R^2 is undefined rather than perfect. statsmodels divides by it and
        # warns; report NaN instead of propagating an infinity.
        with np.errstate(divide="ignore", invalid="ignore"):
            adj_r2 = float(result.rsquared_adj)
            f_statistic = float(result.fvalue)
        if not np.isfinite(adj_r2):
            adj_r2 = float("nan")
        if not np.isfinite(f_statistic):
            f_statistic = float("nan")

    alpha = float(result.params[0])
    log_p0 = float(result.params[1])
    p0 = float(np.exp(log_p0))

    fitted = predict(base_scores, ratios, alpha, p0)

    return PruningLaw(
        alpha=alpha,
        p0=p0,
        alpha_stderr=float(result.bse[0]),
        # Delta method: Var(exp(x)) ~ exp(x)^2 Var(x), so SE(P0) = P0 * SE(log P0).
        p0_stderr=float(p0 * result.bse[1]),
        alpha_pvalue=float(result.pvalues[0]),
        p0_pvalue=float(result.pvalues[1]),
        adj_r2=adj_r2,
        f_statistic=f_statistic,
        train_rmse=rmse(scores, fitted),
        n_obs=int(len(scores)),
    )


def one_shot_calibrate(
    alpha: float,
    observed_score: float,
    base_score: float,
    ratio: float,
) -> float:
    """Re-estimate ``P0`` from a single evaluation, holding ``alpha`` fixed.

    This is the one-shot protocol from the paper: when transferring a law to an
    unseen model or pruner, the decay exponent is reused as-is and only the
    bias term is recalibrated, at the cost of one pruning run:

    .. math::

        \\hat{P}_0 = \\frac{\\mathcal{L}_r}{\\mathcal{L}_0 (1-r)^{\\alpha}}

    It helps when the calibration ratio is representative of the deployment
    regime and hurts when it is not; the paper reports both outcomes.
    """
    if not 0 <= ratio < 1:
        raise ValueError(f"ratio must be in [0, 1), got {ratio}")
    denominator = base_score * (1.0 - ratio) ** alpha
    if denominator <= EPS:
        raise ValueError("Calibration point has a degenerate baseline")
    return float(observed_score / denominator)
