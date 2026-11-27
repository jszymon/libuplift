"""Text reports summarizing uplift model performance."""

from collections.abc import Mapping

import numpy as np
from sklearn.utils.validation import check_array, check_consistent_length, column_or_1d

from ..utils.validation import check_trt
from .bins import iter_quantiles


def _quantile_labels(n_quantiles):
    """Labels of the form '0-10%' for successive quantiles."""
    edges = np.linspace(0, 100, n_quantiles + 1)
    def fmt(e):
        return f"{e:.1f}".rstrip("0").rstrip(".")
    return [f"{fmt(edges[i])}-{fmt(edges[i+1])}%" for i in range(n_quantiles)]

def _column_names(n_trt, show_outcomes, show_counts):
    sfx = (lambda i: f"_{i}") if n_trt > 1 else (lambda i: "")
    names = [f"uplift{sfx(i)}" for i in range(1, n_trt + 1)]
    if show_outcomes:
        names.append("control")
        names.extend(f"treatment{sfx(i)}" for i in range(1, n_trt + 1))
    if show_counts:
        names.append("n_control")
        names.extend(f"n_treatment{sfx(i)}" for i in range(1, n_trt + 1))
    return names

def _group_stats(y_true, w, weighted, idx_groups):
    """Mean response and (weighted) count in each treatment group."""
    outcomes = []
    counts = []
    for idx in idx_groups:
        ww = w[idx]
        n = float(ww.sum()) if weighted else len(idx)
        outcomes.append(np.dot(y_true[idx], ww) / n if n > 0 else np.nan)
        counts.append(n)
    return outcomes, counts

def _single_model_report(y_true, y_score, trt, n_trt, w, weighted,
                         n_quantiles, labels, columns, show_outcomes,
                         show_counts, joint_quantiles):
    report = {}
    q_iter = iter_quantiles(y_score, trt, n_trt, n=n_quantiles,
                            joint=joint_quantiles,
                            sample_weight=w if weighted else None)
    for label, q_idxs in zip(labels, q_iter):
        outcomes, counts = _group_stats(y_true, w, weighted, q_idxs)
        report[label] = _row_dict(outcomes, counts, columns, n_trt,
                                  show_outcomes, show_counts)
    all_idxs = [np.flatnonzero(trt == t) for t in range(n_trt + 1)]
    outcomes, counts = _group_stats(y_true, w, weighted, all_idxs)
    report["overall"] = _row_dict(outcomes, counts, columns, n_trt,
                                  show_outcomes, show_counts)
    return report

def _row_dict(outcomes, counts, columns, n_trt, show_outcomes, show_counts):
    vals = [float(outcomes[i] - outcomes[0]) for i in range(1, n_trt + 1)]
    if show_outcomes:
        vals.extend(float(o) for o in outcomes)
    if show_counts:
        vals.extend(c if isinstance(c, int) else float(c) for c in counts)
    return dict(zip(columns, vals))

def _format_value(v, column, digits):
    if isinstance(v, int):
        return str(v)
    txt = f"{v:.{digits}f}"
    if txt.startswith("-") and float(txt) == 0:
        txt = txt[1:]  # avoid printing -0.000
    return txt

def quantile_report(y_true, y_score, trt, n_trt=None, *, n_quantiles=10,
                    model_names=None, show_outcomes=False, show_counts=False,
                    pos_label=None, sample_weight=None, digits=3,
                    output_dict=False, joint_quantiles=False):
    """Build a text report showing uplift in each quantile of the score.

    Records are sorted by decreasing score and split into
    ``n_quantiles`` quantiles (deciles by default).  The first row
    corresponds to the records with highest scores.  For each
    quantile the uplift, i.e. the difference between mean outcome in
    the treatment and control groups is reported.  Optionally, mean
    outcomes in each group and the number of control and
    treatment records are also reported.  The last row (``overall``)
    gives the statistics for the whole dataset.

    The interface follows :func:`sklearn.metrics.classification_report`.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True outcomes.

    y_score : array-like of shape (n_samples,) or (n_samples, n_models), \
            list or dict of arrays of shape (n_samples,)
        Scores (predicted uplifts) used to order the records.  If a
        2D array, or a list or dict of score vectors is given, reports
        for all models are printed side by side.  Columns of a 2D
        array correspond to models.  For a dict, keys are used as
        model names, for a pandas DataFrame, column names are used
        unless ``model_names`` is given.

    trt : array-like of shape (n_samples,)
        Treatment indicators, 0 denotes the control group.

    n_trt : int, default=None
        Number of treatments.  Inferred from ``trt`` if None.

    n_quantiles : int, default=10
        Number of score quantiles.  Deciles are used by default.

    model_names : list of str, default=None
        Names of the models displayed above their tables.  Cannot be
        given if ``y_score`` is a dict.  If None and ``y_score`` is a
        list or 2D array, models are named 'model 1', 'model 2', ...

    show_outcomes : bool, default=False
        Whether to report mean outcomes in the control and treatment
        groups.

    show_counts : bool, default=False
        Whether to report the number of control and treatment records
        (sums of weights if ``sample_weight`` is given).

    pos_label : int, float, bool or str, default=None
        If given, ``y_true == pos_label`` is used as the outcome.

    sample_weight : array-like of shape (n_samples,), default=None
        Sample weights.  Weighted quantiles and means are used.

    digits : int, default=3
        Number of digits for formatting floating point values.
        Ignored when ``output_dict`` is True.

    output_dict : bool, default=False
        If True, return output as dict.

    joint_quantiles : bool, default=False
        If True, quantiles are computed on all records jointly.
        Otherwise (the default, consistent with :func:`uplift_curve`)
        quantiles are computed separately in each treatment group, so
        each quantile contains the same fraction of every group.

    Notes
    -----
    Quantiles are computed using :func:`iter_quantiles`.  For models
    predicting few distinct values, such as trees, tied scores may
    result in quantiles of unequal sizes, some of them possibly empty
    (reported uplift is then NaN).  Use ``show_counts=True`` to see
    quantile sizes.

    Returns
    -------
    report : str or dict
        Text summary of uplift in each quantile.  If ``output_dict``
        is True, a dict of the form::

            {'0-10%': {'uplift': 0.05, ...},
             '10-20%': {'uplift': 0.03, ...},
             ...
             'overall': {'uplift': 0.01, ...}}

        For multiple models a dict mapping model names to such dicts
        is returned.

    Examples
    --------
    >>> from libuplift.metrics import quantile_report
    >>> y_true = [1, 1, 1, 0, 0, 0, 1, 1]
    >>> y_score = [0.9, 0.8, 0.3, 0.1, 0.7, 0.6, 0.2, 0.4]
    >>> trt = [1, 1, 1, 1, 0, 0, 0, 0]
    >>> print(quantile_report(y_true, y_score, trt, n_trt=1,
    ...                       n_quantiles=2))
             uplift
    <BLANKLINE>
      0-50%   1.000
    50-100%  -0.500
    <BLANKLINE>
    overall   0.250
    <BLANKLINE>
    """
    trt, n_trt = check_trt(trt, n_trt)
    y_true = column_or_1d(check_array(y_true, ensure_2d=False, dtype=None))
    if pos_label is not None:
        y_true = (y_true == pos_label)
    y_true = np.asarray(y_true, dtype=float)
    if sample_weight is not None:
        sample_weight = column_or_1d(check_array(sample_weight,
                                                 ensure_2d=False))
        check_consistent_length(y_true, trt, sample_weight)
    else:
        check_consistent_length(y_true, trt)
    if n_quantiles < 1:
        raise ValueError("n_quantiles must be at least 1")

    # convert scores to a 2D array with one column per model
    if isinstance(y_score, Mapping):
        if model_names is not None:
            raise ValueError("model_names cannot be given when y_score"
                             " is a dict")
        model_names = list(y_score.keys())
        y_score = list(y_score.values())
    elif model_names is None and hasattr(y_score, "columns"):
        model_names = list(y_score.columns)  # pandas DataFrame
    if isinstance(y_score, (list, tuple)) and np.ndim(y_score) == 2:
        y_score = np.column_stack(y_score)  # list of score vectors
    y_score = check_array(y_score, ensure_2d=False)
    single = y_score.ndim == 1 and model_names is None
    y_score = y_score.reshape(y_score.shape[0], -1)
    check_consistent_length(y_true, y_score)
    scores = list(y_score.T)
    if single:
        model_names = [""]
    elif model_names is None:
        model_names = [f"model {i+1}" for i in range(len(scores))]
    model_names = [str(n) for n in model_names]
    if len(model_names) != len(scores):
        raise ValueError(f"Number of model names ({len(model_names)}) does"
                         f" not match number of models ({len(scores)})")
    if len(set(model_names)) != len(model_names):
        raise ValueError("Model names must be unique")

    labels = _quantile_labels(n_quantiles)
    columns = _column_names(n_trt, show_outcomes, show_counts)
    weighted = sample_weight is not None
    w = sample_weight if weighted else np.ones(len(y_true))
    reports = {name: _single_model_report(y_true, s, trt, n_trt,
                                          w, weighted, n_quantiles,
                                          labels, columns, show_outcomes,
                                          show_counts, joint_quantiles)
               for name, s in zip(model_names, scores)}

    if output_dict:
        if single:
            return reports[""]
        return reports

    # text output
    row_labels = labels + ["overall"]
    width = max(len(l) for l in row_labels)
    sep = "  "  # separator between columns
    block_sep = "    "  # separator between models
    cells = {name: {label: [_format_value(reports[name][label][c], c,
                                          digits)
                            for c in columns]
                    for label in row_labels}
             for name in model_names}
    col_widths = [max([len(c), digits + 3]
                      + [len(cells[name][label][j])
                         for name in model_names for label in row_labels])
                  for j, c in enumerate(columns)]
    # widen the last column if a model name does not fit
    block_width = sum(col_widths) + len(sep) * (len(columns) - 1)
    max_name = max(len(n) for n in model_names)
    if max_name > block_width:
        col_widths[-1] += max_name - block_width
        block_width = max_name

    def fmt_block(values):
        return sep.join(v.rjust(w) for v, w in zip(values, col_widths))

    lines = []
    if not single:
        line = " " * width + sep + block_sep.join(n.center(block_width)
                                                  for n in model_names)
        lines.append(line.rstrip())
    lines.append(" " * width + sep
                 + block_sep.join([fmt_block(columns)] * len(model_names)))
    lines.append("")
    for label in row_labels:
        if label == "overall":
            lines.append("")
        lines.append(label.rjust(width) + sep
                     + block_sep.join(fmt_block(cells[name][label])
                                      for name in model_names))
    return "\n".join(lines) + "\n"


def _plot_columns(row, column):
    """Report columns to plot together and their legend labels."""
    def pick(prefix_pred):
        return [c for c in row if prefix_pred(c)]
    if column == "uplift":
        cols = pick(lambda c: c.startswith("uplift"))
    elif column == "outcomes":
        cols = pick(lambda c: c == "control" or c.startswith("treatment"))
    elif column == "counts":
        cols = pick(lambda c: c.startswith("n_"))
    elif column in row:
        cols = [column]
    else:
        cols = []
    if len(cols) == 0:
        hint = ""
        if column in ("outcomes", "counts"):
            hint = (" (pass show_" + column + "=True to quantile_report)")
        raise ValueError(f"Column {column!r} not present in report{hint}")
    group_labels = [c.removeprefix("n_") for c in cols]
    if len(cols) == 1:
        group_labels = [""]
    return cols, group_labels

def plot_quantile_report(report, *, column="uplift", show_overall=True,
                         ax=None):
    """Plot a quantile report as a bar chart.

    Parameters
    ----------
    report : dict
        Report returned by :func:`quantile_report` with
        ``output_dict=True``, either for a single model or for
        multiple models.  For multiple models grouped bars are drawn,
        one color per model.

    column : str, default='uplift'
        What to plot:

        - ``'uplift'``: uplift in each quantile (with multiple
          treatments, bars for all treatments are drawn side by side),
        - ``'outcomes'``: mean outcomes, control and treatment bars
          side by side (requires ``show_outcomes=True`` in
          :func:`quantile_report`),
        - ``'counts'``: numbers of records, control and treatment bars
          side by side (requires ``show_counts=True``),
        - any other column name of the report, e.g. ``'n_control'``,
          plots that column alone.

        When several bars are shown for a model, the control (or first
        treatment) uses a lighter shade of the model's color.

    show_overall : bool, default=True
        Whether to draw horizontal lines at the values in the
        ``overall`` row.

    ax : matplotlib Axes, default=None
        Axes to plot to.  If None, the current axes are used.

    Returns
    -------
    ax : matplotlib Axes
        The axes containing the plot.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb

    if not isinstance(report, Mapping) or len(report) == 0:
        raise ValueError("report must be a non-empty dict returned by"
                         " quantile_report(..., output_dict=True)")
    first = next(iter(report.values()))
    if isinstance(next(iter(first.values())), Mapping):
        reports = report  # multiple models
    else:
        reports = {"": report}
    names = list(reports)
    labels = [k for k in reports[names[0]] if k != "overall"]
    cols, group_labels = _plot_columns(reports[names[0]][labels[0]], column)

    if ax is None:
        ax = plt.gca()
    n_models = len(names)
    n_groups = len(cols)
    colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0"])

    def shade(color, j):
        # lightest shade for the first group, full color for the last
        if n_groups == 1:
            return color
        f = 0.55 * (n_groups - 1 - j) / (n_groups - 1)
        return tuple(c + (1 - c) * f for c in to_rgb(color))

    x = np.arange(len(labels))
    group_width = 0.8
    model_width = group_width / n_models
    bar_width = model_width * 0.9 / n_groups
    for i, name in enumerate(names):
        color = colors[i % len(colors)]
        model_offset = (i - (n_models - 1) / 2) * model_width
        for j, (col, glabel) in enumerate(zip(cols, group_labels)):
            heights = [reports[name][label][col] for label in labels]
            offset = model_offset + (j - (n_groups - 1) / 2) * bar_width
            label = " ".join(t for t in (name, glabel) if t) or None
            ax.bar(x + offset, heights, width=bar_width * 0.92,
                   color=shade(color, j), label=label, zorder=2)

    if show_overall:
        linestyles = ["--", ":", "-.", (0, (5, 1, 1, 1))]
        for j, (col, glabel) in enumerate(zip(cols, group_labels)):
            overall = [reports[name]["overall"][col] for name in names
                       if "overall" in reports[name]]
            if len(overall) == 0:
                continue
            ls = linestyles[j % len(linestyles)]
            olabel = " ".join(t for t in ("overall", glabel) if t)
            if np.allclose(overall, overall[0]):
                ax.axhline(overall[0], color="0.35", ls=ls, lw=1.2,
                           label=olabel, zorder=3)
            else:
                for i, (name, v) in enumerate(zip(names, overall)):
                    ax.axhline(v, color=shade(colors[i % len(colors)], j),
                               ls=ls, lw=1.2, label=f"{name} {olabel}",
                               zorder=3)
    ax.axhline(0, color="0.2", lw=0.8, zorder=2)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45 if len(labels) > 6 else 0,
                       ha="right" if len(labels) > 6 else "center")
    ax.set_xlabel("score quantile")
    ylabels = {"outcomes": "mean outcome", "counts": "number of records"}
    ax.set_ylabel(ylabels.get(column, column))
    ax.grid(axis="y", color="0.9", zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    n_entries = len(ax.get_legend_handles_labels()[0])
    if n_entries > 3:
        # many entries: place legend outside to avoid covering bars
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    elif n_entries > 0:
        ax.legend(frameon=False)
    return ax
