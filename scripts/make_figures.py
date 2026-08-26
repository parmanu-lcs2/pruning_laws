#!/usr/bin/env python3
"""Regenerate the paper's figures.

    python scripts/make_figures.py --out figures/

Note on coverage: the speedup figure covers only the five models with directly
measured inference runtimes. See ``data/README.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pruning_laws import load_results, load_runtime
from pruning_laws.config import (
    ALL_MODELS,
    CORE_MODELS,
    FIGURES_DIR,
    METHOD_LIST,
    RUNTIME_MEASURED_MODELS,
    TASK_LIST,
)
from pruning_laws.plots import (
    plot_fitted_laws,
    plot_performance_grid,
    plot_speedup_grid,
    plot_transfer_errors,
)
from pruning_laws.transfer import family_transfer_table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--runtime", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=FIGURES_DIR)
    parser.add_argument("--format", default="pdf", choices=["pdf", "png", "svg"])
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    ext = args.format

    df_all = load_results(path=args.data, methods=METHOD_LIST, tasks=TASK_LIST)
    models = [m for m in ALL_MODELS if m in set(df_all["model"])]

    for task in TASK_LIST:
        plot_performance_grid(
            df_all, task=task, models=models,
            path=args.out / f"performance_{task.lower()}.{ext}",
        )
        print(f"  performance_{task.lower()}.{ext}")

    plot_fitted_laws(
        df_all, task="Average", models=models,
        path=args.out / f"fitted_laws_average.{ext}",
    )
    print(f"  fitted_laws_average.{ext}")

    runtime_df = load_runtime(path=args.runtime, models=RUNTIME_MEASURED_MODELS)
    plot_speedup_grid(runtime_df, path=args.out / f"speedup.{ext}")
    print(f"  speedup.{ext}  ({runtime_df['model'].nunique()} measured models)")

    df_core = load_results(
        path=args.data, models=CORE_MODELS, methods=METHOD_LIST, tasks=TASK_LIST
    )
    transfer = family_transfer_table(df_core, tasks=TASK_LIST)
    if not transfer.empty:
        plot_transfer_errors(transfer, path=args.out / f"transfer_errors.{ext}")
        print(f"  transfer_errors.{ext}")

    print(f"\nWrote figures to {args.out}/")


if __name__ == "__main__":
    main()
