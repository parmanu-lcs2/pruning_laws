"""Regression tests pinning the published coefficients.

Every number asserted here is transcribed from a table in the paper. If a
change to the pipeline moves any of them, that is a finding, not a test to
relax.
"""

from __future__ import annotations

import numpy as np
import pytest

from pruning_laws import load_results
from pruning_laws.config import (
    ALL_MODELS,
    AVERAGE_TASKS_REDUCED,
    CORE_MODELS,
    METHOD_LIST,
    TASK_LIST,
)
from pruning_laws.fitting import (
    fit_method_task_level,
    fit_model_task_level,
    fit_task_level,
)
from pruning_laws.law import fit_law, one_shot_calibrate, predict, rmse

TOL = 0.005  # tables are reported to 2 decimal places


@pytest.fixture(scope="module")
def core_df():
    """The five models with a complete sweep, on the paper's decile grid."""
    return load_results(models=CORE_MODELS, methods=METHOD_LIST, tasks=TASK_LIST)


@pytest.fixture(scope="module")
def all_df():
    """All ten models, six-task Average, matching Table 2c's conventions."""
    return load_results(
        models=ALL_MODELS,
        methods=METHOD_LIST,
        tasks=TASK_LIST,
        average_tasks=AVERAGE_TASKS_REDUCED,
    )


# --------------------------------------------------------------------------
# Table 2a - task level
# --------------------------------------------------------------------------

TABLE_2A = {
    #  task        alpha   P0     adjR2   F
    "QA": (2.42, 1.45, 0.89, 348.48),
    "Reasoning": (0.22, 0.95, 0.79, 170.83),
    "Language": (0.73, 0.76, 0.96, 947.90),
    "Average": (0.35, 0.85, 0.88, 316.37),
}


@pytest.mark.parametrize("task", list(TABLE_2A))
def test_task_level_matches_paper(core_df, task):
    row = fit_task_level(core_df, tasks=TASK_LIST).set_index("Task").loc[task]
    alpha, p0, adj_r2, f_stat = TABLE_2A[task]

    assert row["alpha"] == pytest.approx(alpha, abs=TOL)
    assert row["P0"] == pytest.approx(p0, abs=TOL)
    assert row["adj_R2"] == pytest.approx(adj_r2, abs=TOL)
    assert round(row["F_statistic"], 2) == pytest.approx(f_stat, abs=0.011)


def test_task_level_test_errors(core_df):
    """Test Error column of Table 2a, to the reported 2 decimal places."""
    table = fit_task_level(core_df, tasks=TASK_LIST).set_index("Task")
    expected = {"QA": 0.04, "Reasoning": 0.06, "Language": 0.03, "Average": 0.05}
    for task, value in expected.items():
        assert round(table.loc[task, "extrapolation_rmse"], 2) == value


# --------------------------------------------------------------------------
# Table 2b - method level
# --------------------------------------------------------------------------

TABLE_2B = {
    "Unstructured": (0.47, 1.22, 0.90, 370.20, 0.15),
    "DepthPruning": (0.13, 0.54, 0.20, 12.21, 0.10),
    "WidthPruning": (0.39, 0.83, 0.70, 103.11, 0.10),
}


@pytest.mark.parametrize("method", list(TABLE_2B))
def test_method_level_matches_paper(core_df, method):
    table = fit_method_task_level(core_df, tasks=TASK_LIST)
    row = table[(table["Method"] == method) & (table["Task"] == "Average")].iloc[0]
    alpha, p0, adj_r2, f_stat, error = TABLE_2B[method]

    assert row["alpha"] == pytest.approx(alpha, abs=TOL)
    assert row["P0"] == pytest.approx(p0, abs=TOL)
    assert row["adj_R2"] == pytest.approx(adj_r2, abs=TOL)
    assert round(row["F_statistic"], 2) == pytest.approx(f_stat, abs=0.011)
    assert round(row["extrapolation_rmse"], 2) == error


def test_depth_pruning_is_the_worst_fit(core_df):
    """The ordering unstructured > width > depth is the paper's central claim
    about operator granularity, so pin the ordering as well as the values."""
    table = fit_method_task_level(core_df, tasks=TASK_LIST)
    avg = table[table["Task"] == "Average"].set_index("Method")["adj_R2"]
    assert avg["Unstructured"] > avg["WidthPruning"] > avg["DepthPruning"]


# --------------------------------------------------------------------------
# Table 2c - model level
# --------------------------------------------------------------------------

#: Eight of the ten rows. OPT-6.7B and LLaMA-13B are omitted: their published
#: values were fitted on a ratio grid that included r = 0.95 and r = 0.99,
#: unlike the other eight rows. See REPRODUCING.md.
TABLE_2C = {
    "OPT-1.3B": (0.26, 0.70, 0.57),
    "OPT-2.7B": (0.30, 0.83, 0.92),
    "LLaMA-3.2-3B": (0.18, 0.48, 0.56),
    "Phi-3-mini": (0.40, 0.64, 0.62),
    "LLaMA-7B": (0.43, 0.85, 0.89),
    "LLaMA-3.1-8B": (0.35, 0.81, 0.88),
    "OPT-13B": (0.37, 0.86, 0.97),
    "OPT-30B": (0.53, 0.99, 0.90),
}


@pytest.mark.parametrize("model", list(TABLE_2C))
def test_model_level_matches_paper(all_df, model):
    table = fit_model_task_level(all_df, tasks=TASK_LIST)
    row = table[(table["Model"] == model) & (table["Task"] == "Average")].iloc[0]
    alpha, p0, adj_r2 = TABLE_2C[model]

    assert row["alpha"] == pytest.approx(alpha, abs=TOL)
    assert row["P0"] == pytest.approx(p0, abs=TOL)
    assert row["adj_R2"] == pytest.approx(adj_r2, abs=TOL)


def test_inconsistent_rows_need_the_extreme_ratios(all_df):
    """OPT-6.7B and LLaMA-13B reproduce only when r = 0.95 / 0.99 are included.

    Documents the Table 2c inconsistency rather than papering over it.
    """
    with_extremes = load_results(
        models=ALL_MODELS,
        methods=METHOD_LIST,
        tasks=TASK_LIST,
        average_tasks=AVERAGE_TASKS_REDUCED,
        ratios=None,
    )
    table = fit_model_task_level(with_extremes, tasks=TASK_LIST)
    table = table[table["Task"] == "Average"].set_index("Model")

    assert table.loc["OPT-6.7B", "alpha"] == pytest.approx(0.19, abs=TOL)
    assert table.loc["LLaMA-13B", "alpha"] == pytest.approx(0.23, abs=TOL)

    # And on the decile grid they land somewhere else entirely.
    on_grid = fit_model_task_level(all_df, tasks=TASK_LIST)
    on_grid = on_grid[on_grid["Task"] == "Average"].set_index("Model")
    assert on_grid.loc["OPT-6.7B", "alpha"] > 0.30
    assert on_grid.loc["LLaMA-13B", "alpha"] > 0.40


# --------------------------------------------------------------------------
# Law mechanics
# --------------------------------------------------------------------------


def test_law_recovers_synthetic_coefficients():
    """A noiseless synthetic sweep must return the coefficients it was built from."""
    ratios = np.arange(0.1, 1.0, 0.1)
    base = np.full_like(ratios, 0.7)
    alpha_true, p0_true = 0.6, 0.9
    scores = base * p0_true * (1 - ratios) ** alpha_true

    law = fit_law(scores, base, ratios)
    assert law.alpha == pytest.approx(alpha_true, abs=1e-9)
    assert law.p0 == pytest.approx(p0_true, abs=1e-9)
    assert law.adj_r2 == pytest.approx(1.0, abs=1e-9)


def test_prediction_is_clipped_at_the_baseline():
    """A law with P0 > 1 must not predict above the unpruned score."""
    predicted = predict([0.7], [0.0], alpha=0.5, p0=1.5)
    assert predicted[0] <= 0.7


def test_one_shot_calibration_is_exact_at_its_own_point():
    """The calibrated P0 must reproduce the calibration observation exactly."""
    p0_hat = one_shot_calibrate(alpha=0.5, observed_score=0.6, base_score=0.7, ratio=0.3)
    back = predict([0.7], [0.3], alpha=0.5, p0=p0_hat)
    assert back[0] == pytest.approx(0.6, abs=1e-12)


def test_rmse_is_rmse_not_mape():
    """Guards against the misnamed helper in the original notebooks."""
    assert rmse([1.0, 2.0], [1.0, 4.0]) == pytest.approx(np.sqrt(2.0))


def test_fit_rejects_degenerate_input():
    with pytest.raises(ValueError):
        fit_law([0.5, 0.4], [0.7, 0.7], [0.1, 0.2])  # fewer than 3 points
    with pytest.raises(ValueError):
        fit_law([0.5] * 3, [0.7] * 3, [0.1, 0.5, 1.0])  # log(1 - 1) undefined
    with pytest.raises(ValueError):
        fit_law([0.5, 0.0, 0.3], [0.7] * 3, [0.1, 0.2, 0.3])  # log(0) undefined


# --------------------------------------------------------------------------
# Preprocessing invariants
# --------------------------------------------------------------------------


def test_depth_smoothing_changes_only_depth_rows():
    with_smoothing = load_results(models=CORE_MODELS, methods=METHOD_LIST)
    without = load_results(models=CORE_MODELS, methods=METHOD_LIST, smooth_depth=False)

    key = ["model", "method", "compression_ratio"]
    merged = with_smoothing.merge(without, on=key, suffixes=("_s", "_n"))
    changed = merged[~np.isclose(merged["Average_s"], merged["Average_n"])]
    assert set(changed["method"]) <= {"DepthPruning"}
    assert len(changed) > 0, "smoothing should actually change something"


def test_baselines_are_attached_and_positive(core_df):
    for task in TASK_LIST:
        assert f"{task}_base" in core_df.columns
        assert (core_df[f"{task}_base"] > 0).all()
    assert "base" not in set(core_df["method"])


def test_default_grid_excludes_extreme_ratios(core_df):
    assert core_df["compression_ratio"].max() == pytest.approx(0.9)


# --------------------------------------------------------------------------
# Speedup laws (Appendix Table 5)
# --------------------------------------------------------------------------

RUNTIME_TABLE = {
    #  method          alpha  T0    adjR2  F
    "Unstructured": (0.01, 0.82, 0.02, 2.01),
    "DepthPruning": (0.37, 0.81, 0.49, 43.69),
    "WidthPruning": (0.08, 1.04, 0.12, 6.99),
}


@pytest.mark.parametrize("method", list(RUNTIME_TABLE))
def test_runtime_law_matches_paper(method):
    from pruning_laws import load_runtime
    from pruning_laws.config import RUNTIME_MEASURED_MODELS
    from pruning_laws.runtime import fit_runtime_levels

    df = load_runtime(models=RUNTIME_MEASURED_MODELS)
    row = fit_runtime_levels(df, by=["method"]).set_index("Method").loc[method]
    alpha, t0, adj_r2, f_stat = RUNTIME_TABLE[method]

    assert row["alpha"] == pytest.approx(alpha, abs=TOL)
    assert row["T0"] == pytest.approx(t0, abs=TOL)
    assert row["adj_R2"] == pytest.approx(adj_r2, abs=TOL)
    assert round(row["F_statistic"], 2) == pytest.approx(f_stat, abs=0.011)


def test_runtime_rows_are_not_duplicated():
    """The raw CSV repeats rows; the loader must collapse them.

    Left unhandled this doubles n, which inflates F by exactly 2x.
    """
    from pruning_laws import load_runtime
    from pruning_laws.config import RUNTIME_MEASURED_MODELS

    df = load_runtime(models=RUNTIME_MEASURED_MODELS)
    assert not df.duplicated(["model", "method", "compression_ratio"]).any()
    assert len(df) == 135


def test_speedup_is_reciprocal_of_runtime_ratio():
    from pruning_laws import load_runtime

    df = load_runtime()
    assert np.allclose(df["speedup"], 1.0 / df["runtime_ratio"])


# --------------------------------------------------------------------------
# Transfer (Table 3)
# --------------------------------------------------------------------------

TABLE_3 = {
    #  pruner        zero-shot  one-shot
    "LLM Pruner": (0.10, 0.06),
    "SlimGPT": (0.13, 0.05),
    "SVD-LLM": (0.13, 0.17),
    "PruneNet": (0.04, 0.03),
}


@pytest.mark.parametrize("pruner", list(TABLE_3))
def test_unseen_pruner_transfer_matches_paper(core_df, pruner):
    from pruning_laws import load_baseline_methods
    from pruning_laws.transfer import method_transfer_table

    table = method_transfer_table(core_df, load_baseline_methods(), task="Reasoning")
    row = table[table["Pruner"] == pruner].iloc[0]
    zero, one = TABLE_3[pruner]

    assert round(row["zero_shot_rmse"], 2) == pytest.approx(zero, abs=0.011)
    assert round(row["one_shot_rmse"], 2) == pytest.approx(one, abs=0.011)


def test_one_shot_does_not_always_help(core_df):
    """SVD-LLM gets worse under one-shot calibration; the claim that one-shot
    uniformly improves transfer is false and the test pins that."""
    from pruning_laws import load_baseline_methods
    from pruning_laws.transfer import method_transfer_table

    table = method_transfer_table(core_df, load_baseline_methods(), task="Reasoning")
    svd = table[table["Pruner"] == "SVD-LLM"].iloc[0]
    assert svd["one_shot_rmse"] > svd["zero_shot_rmse"]


def test_same_family_training_data_helps(core_df):
    """In-distribution transfer must beat out-of-distribution on average."""
    from pruning_laws.transfer import family_transfer_table

    table = family_transfer_table(core_df, tasks=TASK_LIST)
    assert (table["id_rmse"] < table["ood_rmse"]).mean() > 0.9
    assert table["reduction"].mean() > 0.2
