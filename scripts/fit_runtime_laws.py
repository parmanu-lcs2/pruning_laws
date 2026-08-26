#!/usr/bin/env python3
"""Fit speedup laws on measured inference runtimes.

    python scripts/fit_runtime_laws.py --out results/

The performance law is hardware-independent; the speedup law is not. Depth and
width pruning yield dense smaller sub-networks and realise their gains on any
standard accelerator, whereas unstructured pruning needs N:M structured-sparse
kernel support to realise anything at all. Its near-flat exponent below is a
property of the backend these timings were taken on.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pruning_laws import load_runtime
from pruning_laws.config import RESULTS_DIR, RUNTIME_MEASURED_MODELS
from pruning_laws.runtime import fit_runtime_levels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    df = load_runtime(path=args.runtime, models=RUNTIME_MEASURED_MODELS)
    print(f"Loaded measured runtimes for {df['model'].nunique()} models: "
          f"{', '.join(sorted(df['model'].unique()))}")

    by_method = fit_runtime_levels(df, by=["method"])
    by_method.to_csv(args.out / "runtime_method_level.csv", index=False)
    print("\nMethod-level speedup laws:")
    print(by_method.round(3).to_string(index=False))

    by_model = fit_runtime_levels(df, by=["method", "model"])
    by_model.to_csv(args.out / "runtime_method_model_level.csv", index=False)
    print(f"\nWrote {len(by_model)} per-model fits to "
          f"{args.out / 'runtime_method_model_level.csv'}")


if __name__ == "__main__":
    main()
