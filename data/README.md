# Data

Evaluation results behind the paper. All files are CSV with a header row.

## `all_results.csv`

Downstream performance of every model under every pruner and ratio.

| Column | Meaning |
|---|---|
| `model` | Checkpoint identifier |
| `method` | `sparsegpt_unstructured`, `laco`, `slicegpt`, or `base` |
| `compression_ratio` | Pruning ratio `r`; `0` marks the unpruned baseline |
| `finetune_size` | Recovery fine-tuning examples; `0` throughout this file |
| `arc_challenge`, `arc_easy`, `piqa`, `hellaswag`, `winogrande` | Reasoning accuracy |
| `coqa` | QA accuracy |
| `wikitext`, `lambada_openai` | Perplexity — **lower is better**, unlike every other column |
| `mmlu_*` | Knowledge accuracy; collected but not used in the paper |

Three things the loader does that a naive read will not:

- **Perplexity is mapped to `1 / log(ppl)`** so it is bounded in `(0, 1)` and
  higher-is-better, like the accuracy columns it gets averaged with.
- **`wikitext = 0` is treated as missing, not as a perplexity.** Seven rows
  (LLaMA-3.2-3B under width pruning, `r >= 0.3`) carry a literal `0`, which is
  not a possible perplexity — the evaluation did not run. Pushed through
  `1 / log(ppl)` and then clipped, it would become a near-zero score and drag
  down the Language and Average aggregates for that model. The loader sets it
  to `NaN` and warns, so family means skip it. Running the scripts prints that
  warning; that is expected.
- **Ratios above 0.9 are excluded by default.** The file contains four
  width-pruning points at `r = 0.95` and `r = 0.99` (OPT-6.7B and LLaMA-13B),
  collected later for a separate extreme-pruning analysis. They sit deep in the
  collapse region and roughly halve the fitted exponent for those two models.
  See `REPRODUCING.md`.

## `baseline_methods.csv`

Published reasoning-task numbers for four pruners not run in-house — LLM Pruner,
SlimGPT, SVD-LLM, PruneNet — transcribed from their respective papers, on
LLaMA-7B. Each paper reports its own ratios, so coverage is uneven (2–4 points
per method). These are the targets for the zero-shot and one-shot transfer
experiment.

## `runtime.csv`

Wall-clock inference latency, in seconds, on an autoregressive language modeling
benchmark.

**Coverage: five models only** — OPT-2.7B, OPT-6.7B, OPT-13B, LLaMA-7B and
LLaMA-13B. These are the models that were actually timed.

The paper's Figure 1B shows speedup curves for all ten models. The five curves
without measurements were filled in from a measured model of similar size plus
jitter, as proxies. Those proxy curves are **not** included here and are not
reproducible from this repository: `scripts/make_figures.py` plots the five
measured models only. Treat any speedup number for OPT-1.3B, OPT-30B,
LLaMA-3.2-3B, LLaMA-3.1-8B or Phi-3-mini as an estimate rather than a
measurement.

Note also that some rows are duplicated in the raw file (two method spellings
that normalise to one name). `load_runtime` deduplicates; joining without doing
so doubles every observation and inflates the F statistic by exactly 2×.

## `oss_results.csv`

Depth-pruning sweep on GPT-OSS-20B, a mixture-of-experts model, pruned with
ShortGPT at `r ∈ {0.1, …, 0.8}`. Adds CommonsenseQA to the task set and omits
HellaSwag and WikiText.

**Caveat on the CoQA baseline.** The unpruned model scores 0.023 on CoQA while
the 10%-pruned model scores 0.729. Every other task's baseline is the highest
value in its column; CoQA's is the lowest. This is consistent with a failed
baseline evaluation rather than a real effect, and it is what produces the
`P₀ = 38.86` reported for CoQA. It also propagates into the QA-group and Average
fits: excluding CoQA moves the Average exponent from 0.48 to 0.38 and `P₀` from
0.89 to 0.79. Anyone building on this sweep should re-run that evaluation.

## Metric conventions

- Reasoning and QA: accuracy in `[0, 1]`, higher is better.
- Language modeling: perplexity in `(1, ∞)`, lower is better, mapped to
  `1 / log(ppl)` by the loader.
- Scores are clipped to `[0.001, 0.999]` before the log transform, so a fully
  collapsed model does not produce `log(0)`.
