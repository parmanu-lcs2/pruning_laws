"""Canonical names, task groupings and dataset-level constants.

Everything that the analysis treats as a fixed vocabulary lives here, so that
adding a model, a pruner or a task is a one-line change rather than a
find-and-replace across scripts.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"

# --------------------------------------------------------------------------
# Numerical constants
# --------------------------------------------------------------------------

#: Scores are clipped into ``[EPS, 1 - EPS]`` before the log transform, so that
#: a collapsed model (accuracy 0) does not produce ``log(0)``.
EPS = 1e-3

#: Ratio at which the unpruned baseline is recorded in the results CSVs. The
#: raw files use a nominal 0 or 0.001 depending on the run; both are treated as
#: "the base model" via the ``method == 'base'`` column, and this value is only
#: used when a numeric placeholder is required.
BASE_RATIO = 0.001

#: The pruning grid the paper sweeps and fits on: 10% to 90% in steps of 10%.
#:
#: ``data/all_results.csv`` additionally contains four points at r = 0.95 and
#: r = 0.99, collected later for the extreme-pruning analysis. Those points sit
#: deep in the collapse region where the power law no longer holds, and
#: including them changes the fitted coefficients substantially -- the QA
#: exponent drops from 2.42 to 1.83. They are therefore excluded from the main
#: fits by default. Pass ``ratios=None`` to :func:`~pruning_laws.data.load_results`
#: to fit on everything.
DEFAULT_RATIO_GRID = tuple(round(0.1 * i, 1) for i in range(1, 10))

# --------------------------------------------------------------------------
# Name normalisation
# --------------------------------------------------------------------------

#: Raw checkpoint identifiers as they appear in the evaluation dumps, mapped to
#: the display names used throughout the paper.
MODEL_RENAMES = {
    "opt-1.3b": "OPT-1.3B",
    "opt-2.7b": "OPT-2.7B",
    "opt-6.7b": "OPT-6.7B",
    "opt-13b": "OPT-13B",
    "opt-30b": "OPT-30B",
    "Llama-2-7b-hf": "LLaMA-7B",
    "Llama-2-13b-hf": "LLaMA-13B",
    "Llama-3.1-8B": "LLaMA-3.1-8B",
    "Llama-3.2-3B": "LLaMA-3.2-3B",
    "Phi-3-mini-4k-instruct": "Phi-3-mini",
}

#: Pruning implementations mapped to the three structural families the paper
#: reports. The family, not the specific implementation, is what the
#: method-level laws are fitted over.
METHOD_RENAMES = {
    "sparsegpt_unstructured": "Unstructured",
    "sparsegpt/unstructured/": "Unstructured",
    "laco": "DepthPruning",
    "slicegpt": "WidthPruning",
    "prunenet": "CalibFreeWidthPruning",
    "shortgpt": "DepthPruning",
}

#: Human-readable labels for the three families, used in figures and tables.
METHOD_LABELS = {
    "Unstructured": "Unstructured",
    "DepthPruning": "Depth",
    "WidthPruning": "Width",
    "CalibFreeWidthPruning": "Width (calibration-free)",
}

# --------------------------------------------------------------------------
# Tasks
# --------------------------------------------------------------------------

#: Tasks reported as accuracy in ``[0, 1]``; used as-is.
ACCURACY_TASKS = [
    "arc_challenge",
    "arc_easy",
    "piqa",
    "hellaswag",
    "winogrande",
    "coqa",
    "commonsense_qa",
]

#: Tasks reported as perplexity in ``(1, inf)``. These are mapped to
#: ``1 / log(ppl)`` so that higher is better and the metric lives in ``(0, 1)``,
#: matching the accuracy tasks. See ``data.normalise_perplexity``.
PERPLEXITY_TASKS = ["wikitext", "lambada_openai"]

#: Task families. A family score is the unweighted mean of its members that are
#: present in the dataframe, so a sweep that omits a task still produces a
#: family score over whatever it does cover.
TASK_GROUPS = {
    "Reasoning": ["arc_challenge", "arc_easy", "piqa", "hellaswag", "winogrande"],
    "QA": ["coqa", "commonsense_qa"],
    "Language": ["wikitext", "lambada_openai"],
}

#: ``Average`` is the mean over the individual tasks, not the mean of the three
#: family scores. The two differ whenever the families have unequal sizes, and
#: the paper reports the former.
#:
#: All eight tasks. This is the definition behind Tables 2a and 2b.
AVERAGE_TASKS_FULL = [
    "coqa",
    "arc_challenge",
    "arc_easy",
    "piqa",
    "winogrande",
    "hellaswag",
    "wikitext",
    "lambada_openai",
]

#: Six tasks, dropping PIQA and WikiText. This is the definition behind
#: Table 2c, whose fits were produced by a later notebook that had narrowed the
#: set. The two definitions give visibly different coefficients, so which one is
#: in use must be stated rather than assumed; see ``REPRODUCING.md``.
AVERAGE_TASKS_REDUCED = [
    "coqa",
    "arc_challenge",
    "arc_easy",
    "winogrande",
    "hellaswag",
    "lambada_openai",
]

#: Default for new analyses: use every task the sweep covers.
AVERAGE_TASKS = AVERAGE_TASKS_FULL

#: Order in which task columns are reported.
TASK_LIST = ["QA", "Reasoning", "Language", "Average"]

# --------------------------------------------------------------------------
# Cohorts
# --------------------------------------------------------------------------

#: The five models with a complete sweep across all three pruning families.
#: These are the models the main text fits its method-level laws over.
CORE_MODELS = ["OPT-2.7B", "OPT-6.7B", "LLaMA-7B", "OPT-13B", "LLaMA-13B"]

#: Every model that appears in at least one sweep, in increasing parameter
#: count. Used for the ten-panel figures.
ALL_MODELS = [
    "OPT-1.3B",
    "OPT-2.7B",
    "LLaMA-3.2-3B",
    "Phi-3-mini",
    "OPT-6.7B",
    "LLaMA-7B",
    "LLaMA-3.1-8B",
    "OPT-13B",
    "LLaMA-13B",
    "OPT-30B",
]

#: Model families, used for the in-distribution vs out-of-distribution transfer
#: experiment: ID means "another model from the same family was in the training
#: split", OOD means "no same-family model was".
MODEL_FAMILIES = {
    "LLaMA": ["LLaMA-7B", "LLaMA-13B"],
    "OPT": ["OPT-2.7B", "OPT-6.7B", "OPT-13B"],
}

#: The three families fitted in the method-level laws.
METHOD_LIST = ["Unstructured", "DepthPruning", "WidthPruning"]

#: Models with directly measured inference runtime. The published runtime sweep
#: covers only these; see ``runtime.py`` and ``data/README.md``.
RUNTIME_MEASURED_MODELS = [
    "OPT-2.7B",
    "OPT-6.7B",
    "OPT-13B",
    "LLaMA-7B",
    "LLaMA-13B",
]

# --------------------------------------------------------------------------
# Evaluation protocol
# --------------------------------------------------------------------------

#: Rolling extrapolation splits train on ratios below the cut and test on
#: ratios at or above it, for every cut in this range. A cut of 0.2 leaves only
#: a single training ratio, which cannot support a two-parameter fit, so the
#: sweep starts above it.
EXTRAPOLATION_MIN_RATIO = 0.2
EXTRAPOLATION_MAX_RATIO = 0.9

#: The runtime law is noisier at low ratios, where the measured speedup is
#: dominated by fixed overhead, so its rolling sweep starts one step later.
RUNTIME_EXTRAPOLATION_MIN_RATIO = 0.3
