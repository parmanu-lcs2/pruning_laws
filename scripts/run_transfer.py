#!/usr/bin/env python3
"""Transferability experiments: across model families, pruners, and tasks.

Reproduces Figure 4 (in-distribution vs out-of-distribution model transfer) and
Table 3 (zero-shot and one-shot transfer to unseen pruners).

    python scripts/run_transfer.py --out results/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pruning_laws import load_baseline_methods, load_results
from pruning_laws.config import CORE_MODELS, METHOD_LIST, RESULTS_DIR, TASK_LIST
from pruning_laws.evaluation import cross_task_error, methodwise_cv, to_fit_frame
from pruning_laws.transfer import family_transfer_table, method_transfer_table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--baselines", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    df = load_results(
        path=args.data, models=CORE_MODELS, methods=METHOD_LIST, tasks=TASK_LIST
    )

    # ---- Across model families -------------------------------------------
    family = family_transfer_table(df, tasks=TASK_LIST)
    family.to_csv(args.out / "transfer_model_family.csv", index=False)
    print("In-distribution vs out-of-distribution transfer (RMSE):")
    print(family.round(3).to_string(index=False))
    if not family.empty:
        print(f"\n  Mean error reduction from same-family training data: "
              f"{family['reduction'].mean():.1%}")

    # ---- Across pruning methods ------------------------------------------
    rows = []
    for task in TASK_LIST:
        frame = to_fit_frame(df, task)
        for method in METHOD_LIST:
            rows.append({
                "Task": task,
                "Held-out method": method,
                "rmse": methodwise_cv(frame, method),
            })
    method_cv = pd.DataFrame(rows)
    method_cv.to_csv(args.out / "transfer_method_heldout.csv", index=False)
    print("\nLeave-one-pruner-out transfer (RMSE):")
    print(method_cv.round(3).to_string(index=False))

    # ---- Across tasks ------------------------------------------------------
    families = [t for t in TASK_LIST if t != "Average"]
    rows = []
    for task in families:
        others = [t for t in families if t != task]
        rows.append({
            "Held-out task": task,
            "Trained on": ", ".join(others),
            "rmse": cross_task_error(df, task, others),
        })
    task_cv = pd.DataFrame(rows)
    task_cv.to_csv(args.out / "transfer_task_heldout.csv", index=False)
    print("\nCross-task transfer (RMSE):")
    print(task_cv.round(3).to_string(index=False))

    # ---- To unseen pruners -------------------------------------------------
    baselines = load_baseline_methods(path=args.baselines)
    unseen = method_transfer_table(df, baselines, task="Reasoning")
    unseen.to_csv(args.out / "transfer_unseen_pruners.csv", index=False)
    print("\nZero-shot and one-shot transfer to unseen pruners (RMSE, Reasoning):")
    print(
        unseen[["Family", "Pruner", "zero_shot_rmse", "one_shot_rmse", "n_test_points"]]
        .round(3)
        .to_string(index=False)
    )
    if not unseen.empty:
        worse = unseen[unseen["one_shot_rmse"] > unseen["zero_shot_rmse"]]
        if len(worse):
            print("\n  One-shot calibration made these worse: "
                  f"{', '.join(worse['Pruner'])}. Recalibrating P0 from a single "
                  "point helps only when that point is representative of the "
                  "regime being predicted.")


if __name__ == "__main__":
    main()
