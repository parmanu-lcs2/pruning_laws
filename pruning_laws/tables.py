"""Export fitted-law tables to CSV and LaTeX.

The LaTeX writers emit ``tabular`` bodies matching the paper's tables, so the
output can be dropped into a document with ``\\input{}``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

__all__ = ["format_estimate", "to_paper_table", "to_latex", "write_table"]


def format_estimate(value: float, stderr: float, digits: int = 2) -> str:
    """Render ``value ± stderr`` for a LaTeX table cell."""
    if pd.isna(value):
        return "--"
    if pd.isna(stderr):
        return f"{value:.{digits}f}"
    return f"{value:.{digits}f} $\\pm$ {stderr:.{digits}f}"


def to_paper_table(
    df: pd.DataFrame,
    error_column: str = "extrapolation_rmse",
    digits: int = 2,
) -> pd.DataFrame:
    """Condense a fit table into the columns the paper reports.

    Parameters
    ----------
    df
        Output of a ``pruning_laws.fitting`` function.
    error_column
        Which held-out error to report as "Test Error". The paper uses
        ``extrapolation_rmse`` (the rolling forward split).
    """
    id_cols = [c for c in ("Method", "Model", "Task") if c in df.columns]
    out = df[id_cols].copy()

    out["$\\alpha$"] = [
        format_estimate(a, s, digits)
        for a, s in zip(df["alpha"], df.get("alpha_stderr", [None] * len(df)))
    ]
    out["$P_0$"] = [
        format_estimate(p, s, digits)
        for p, s in zip(df["P0"], df.get("P0_stderr", [None] * len(df)))
    ]
    out["Adj $R^2$"] = df["adj_R2"].round(2)
    out["F Statistic"] = df["F_statistic"].round(2)
    out["Test Error"] = df[error_column].round(2)
    return out


def _tabular(df: pd.DataFrame) -> str:
    """Render a dataframe as a booktabs ``tabular``.

    Written out by hand rather than via ``DataFrame.to_latex``, which pulls in
    jinja2 on recent pandas and emits styling the paper does not use. Cell
    contents are passed through unescaped, because they already contain math
    such as ``$\\pm$``.
    """
    #: Left-align identifier columns, right-align everything numeric.
    id_cols = {"Method", "Model", "Task"}
    spec = "".join("l" if c in id_cols else "r" for c in df.columns)

    lines = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule"]
    lines.append(" & ".join(f"\\textbf{{{c}}}" for c in df.columns) + " \\\\")
    lines.append("\\midrule")
    for _, row in df.iterrows():
        lines.append(" & ".join(str(v) for v in row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def to_latex(df: pd.DataFrame, caption: str = "", label: str = "") -> str:
    """Render a dataframe as a standalone LaTeX table."""
    body = _tabular(df)
    if not caption and not label:
        return body + "\n"

    parts = ["\\begin{table}[!htb]", "\\centering", body]
    if caption:
        parts.append(f"\\caption{{{caption}}}")
    if label:
        parts.append(f"\\label{{{label}}}")
    parts.append("\\end{table}")
    return "\n".join(parts) + "\n"


def write_table(
    df: pd.DataFrame,
    path: str | Path,
    caption: str = "",
    label: str = "",
    error_column: str = "extrapolation_rmse",
) -> None:
    """Write a fit table as both CSV and LaTeX, next to each other."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    formatted = to_paper_table(df, error_column=error_column)
    formatted.to_csv(path.with_suffix(".csv"), index=False)
    path.with_suffix(".tex").write_text(to_latex(formatted, caption, label))
