#!/usr/bin/env python3
"""Fit the pruning law at every level of aggregation and write the tables.

Reproduces Table 2 (a, b, c) of the paper.

    python scripts/fit_laws.py --out results/
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pruning_laws import load_results
from pruning_laws.config import CORE_MODELS, METHOD_LIST, RESULTS_DIR, TASK_LIST
from pruning_laws.fitting import (
    fit_method_model_task_level,
    fit_method_task_level,
    fit_model_task_level,
    fit_task_level,
)
from pruning_laws.tables import write_table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=None,
                        help="Results CSV (default: data/all_results.csv)")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR,
                        help="Output directory")
    parser.add_argument("--all-models", action="store_true",
                        help="Fit over every model, not just the five with a "
                             "complete sweep across all three pruning families")
    parser.add_argument("--no-smooth-depth", action="store_true",
                        help="Skip the depth-pruning smoothing step; "
                             "published depth coefficients will not reproduce")
    parser.add_argument("--robust", action="store_true",
                        help="Fit with Huber regression instead of OLS")
    args = parser.parse_args()

    df = load_results(
        path=args.data,
        models=None if args.all_models else CORE_MODELS,
        methods=METHOD_LIST,
        tasks=TASK_LIST,
        smooth_depth=not args.no_smooth_depth,
    )
    print(f"Loaded {len(df)} pruned observations "
          f"across {df['model'].nunique()} models and {df['method'].nunique()} methods.")

    args.out.mkdir(parents=True, exist_ok=True)
    kwargs = {"tasks": TASK_LIST, "robust": args.robust}

    jobs = [
        ("task_level", fit_task_level,
         "Task-level pruning laws, pooled over models and pruning methods.",
         "tab:task_level"),
        ("method_task_level", fit_method_task_level,
         "Method-task-level pruning laws, pooled over models.",
         "tab:method_level"),
        ("model_task_level", fit_model_task_level,
         "Model-task-level pruning laws, pooled over pruning methods.",
         "tab:model_level"),
        ("method_model_task_level", fit_method_model_task_level,
         "Fully disaggregated pruning laws.",
         "tab:method_model_level"),
    ]

    for name, fn, caption, label in jobs:
        table = fn(df, **kwargs)
        write_table(table, args.out / name, caption=caption, label=label)
        table.to_csv(args.out / f"{name}_full.csv", index=False)
        print(f"  {name}: {len(table)} fits -> {args.out / name}.{{csv,tex}}")

    average = fit_task_level(df, **kwargs)
    print("\nTask-level summary:")
    print(
        average[["Task", "alpha", "P0", "adj_R2", "F_statistic", "extrapolation_rmse"]]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
