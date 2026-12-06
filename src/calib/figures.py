"""Figures.

Five figures are produced, each answering one of the research questions:

1. ``reliability_grid``  reliability diagrams, one panel per model, one line per
   calibration method, with bootstrap bands. This is the calibration plot the
   reporting guidance asks for.
2. ``metric_comparison`` point-and-interval plot of a metric across all
   configurations, so overlapping intervals are visible rather than implied.
3. ``discrimination_vs_calibration`` AUROC against ECE, which shows directly
   whether a model can rank well and still be badly calibrated.
4. ``decision_curves``   net benefit against threshold probability, with the
   treat-all and treat-none reference strategies.
5. ``calibration_effect`` change in ECE caused by each calibration method,
   which is the figure for the question of whether recalibration helps.

Colours come from matplotlib's default cycle and every figure is also
distinguishable by marker and line style, so the figures survive greyscale
printing and are readable with colour vision deficiency.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import calibration as calib_mod  # noqa: E402
from . import metrics as metrics_mod  # noqa: E402
from . import models as models_mod  # noqa: E402

LOGGER = logging.getLogger(__name__)

LINESTYLES = ["-", "--", "-.", ":"]
MARKERS = ["o", "s", "^", "D", "v", "P"]

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})


def _label_model(name: str) -> str:
    try:
        return models_mod.get(name).label
    except ValueError:
        return name.replace("_", " ").title()


def _short_model(name: str) -> str:
    """A short label for crowded axes, unambiguous between families."""
    try:
        return models_mod.get(name).short
    except (ValueError, AttributeError):
        return name.replace("_", " ").title()


def _order_models(names) -> list[str]:
    """Order models as the registry declares them, not alphabetically.

    The registry runs reference model first, then the tree family in order of
    complexity, then the neural model, which is how the results read most
    naturally.
    """
    declared = list(models_mod.REGISTRY)
    present = set(names)
    ordered = [n for n in declared if n in present]
    return ordered + sorted(present - set(ordered))


def _label_calibrator(name: str) -> str:
    return calib_mod.LABELS.get(name, name.title())


def _bootstrap_reliability(y: np.ndarray, p: np.ndarray, *, n_bins: int,
                           strategy: str, n_boot: int, seed: int = 0):
    """Bootstrap the reliability curve to get bands on the observed rate.

    Calibration curves estimated on limited data are unstable, so the bands
    are reported rather than a single line that looks more certain than it is.
    """
    rng = np.random.default_rng(seed)
    base = metrics_mod.reliability_curve(y, p, n_bins=n_bins, strategy=strategy)
    n_points = len(base["predicted"])
    if n_points == 0 or n_boot <= 0:
        return base, None, None

    draws = np.full((n_boot, n_points), np.nan)
    for b in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        curve = metrics_mod.reliability_curve(y[idx], p[idx], n_bins=n_bins,
                                              strategy=strategy)
        k = min(n_points, len(curve["observed"]))
        draws[b, :k] = curve["observed"][:k]

    with np.errstate(all="ignore"):
        lo = np.nanpercentile(draws, 2.5, axis=0)
        hi = np.nanpercentile(draws, 97.5, axis=0)
    return base, lo, hi


def reliability_grid(predictions: pd.DataFrame, out_path: Path, *,
                     dataset: str | None = None, n_bins: int = 10,
                     strategy: str = "quantile", n_boot: int = 500) -> Path:
    """Reliability diagrams: one panel per model, one line per calibrator."""
    if dataset is not None:
        predictions = predictions[predictions["dataset"] == dataset]
    if predictions.empty:
        raise ValueError("no predictions to plot")

    models = _order_models(predictions["model"].unique())
    calibrators = [c for c in ["raw", "platt", "isotonic", "beta"]
                   if c in set(predictions["calibrator"])]
    n_cols = min(3, len(models))
    n_rows = int(np.ceil(len(models) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.0 * n_cols, 3.7 * n_rows),
                             squeeze=False)

    for position, model in enumerate(models):
        ax = axes[position // n_cols][position % n_cols]
        ax.plot([0, 1], [0, 1], color="0.4", lw=1, zorder=1)

        upper = 0.0
        for index, calibrator in enumerate(calibrators):
            chunk = predictions[(predictions["model"] == model) &
                                (predictions["calibrator"] == calibrator)]
            if chunk.empty:
                continue
            y = chunk["y_true"].to_numpy().astype(int)
            p = chunk["y_prob"].to_numpy()
            curve, lo, hi = _bootstrap_reliability(
                y, p, n_bins=n_bins, strategy=strategy,
                n_boot=n_boot if calibrator == "raw" else 0,
            )
            ece = metrics_mod.expected_calibration_error(
                y, p, n_bins=n_bins, strategy=strategy)
            ax.plot(curve["predicted"], curve["observed"],
                    marker=MARKERS[index % len(MARKERS)],
                    linestyle=LINESTYLES[index % len(LINESTYLES)],
                    ms=3.5, lw=1.4,
                    label=f"{_label_calibrator(calibrator)} (ECE {ece:.3f})")
            if lo is not None:
                ax.fill_between(curve["predicted"], lo, hi, alpha=0.15, lw=0)
            upper = max(upper, float(np.nanmax(curve["predicted"])),
                        float(np.nanmax(curve["observed"])))

        limit = min(1.0, max(0.12, upper * 1.15))
        ax.set_xlim(0, limit)
        ax.set_ylim(0, limit)
        ax.set_title(_label_model(model))
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed event rate")
        ax.legend(fontsize=7, loc="upper left")

    for position in range(len(models), n_rows * n_cols):
        axes[position // n_cols][position % n_cols].axis("off")

    name = dataset or predictions["dataset"].iloc[0]
    fig.suptitle(f"Reliability diagrams: {name}", y=1.0, fontsize=11)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    LOGGER.info("wrote %s", out_path)
    return out_path


def metric_comparison(summary: pd.DataFrame, metric: str, out_path: Path, *,
                      dataset: str | None = None) -> Path:
    """Point-and-interval plot of one metric across every configuration."""
    frame = summary if dataset is None else summary[summary["dataset"] == dataset]
    mean_col, lo_col, hi_col = f"{metric}_mean", f"{metric}_lo", f"{metric}_hi"
    if mean_col not in frame.columns or frame.empty:
        raise ValueError(f"{metric} not available in the summary")

    frame = frame.sort_values(mean_col)
    calibrators = [c for c in ["raw", "platt", "isotonic", "beta"]
                   if c in set(frame["calibrator"])]
    models = _order_models(frame["model"].unique())

    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(models) * len(calibrators) + 1.4))
    ticks, labels = [], []
    row = 0
    for model in models:
        for index, calibrator in enumerate(calibrators):
            cell = frame[(frame["model"] == model) & (frame["calibrator"] == calibrator)]
            if cell.empty:
                continue
            mean = float(cell[mean_col].iloc[0])
            lo = float(cell[lo_col].iloc[0]) if lo_col in cell else mean
            hi = float(cell[hi_col].iloc[0]) if hi_col in cell else mean
            ax.errorbar(mean, row, xerr=[[mean - lo], [hi - mean]],
                        fmt=MARKERS[index % len(MARKERS)], ms=5, capsize=2.5,
                        color=f"C{index}",
                        label=_label_calibrator(calibrator) if row == 0 or
                        _label_calibrator(calibrator) not in labels else None)
            ticks.append(row)
            labels.append(f"{_label_model(model)} / {_label_calibrator(calibrator)}")
            row += 1
        row += 0.6

    ideal = metrics_mod.IDEAL_VALUES.get(metric)
    if ideal is not None:
        ax.axvline(ideal, color="0.4", lw=1, ls="--", label=f"ideal = {ideal:g}")

    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.invert_yaxis()
    direction = "lower is better" if metric in metrics_mod.LOWER_IS_BETTER else (
        f"ideal {ideal:g}" if ideal is not None else "higher is better")
    ax.set_xlabel(f"{metric}  ({direction})")
    name = dataset or "all datasets"
    ax.set_title(f"{metric} by model and calibration method: {name}", fontsize=10)

    handles, legend_labels = ax.get_legend_handles_labels()
    unique: dict[str, object] = {}
    for handle, legend_label in zip(handles, legend_labels):
        unique.setdefault(legend_label, handle)
    ax.legend(unique.values(), unique.keys(), fontsize=7.5, loc="best")

    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    LOGGER.info("wrote %s", out_path)
    return out_path


def discrimination_vs_calibration(summary: pd.DataFrame, out_path: Path) -> Path:
    """AUROC against ECE: the headline figure of the study.

    A point in the lower right ranks well and is well calibrated. A point in
    the upper right ranks well but should not be read as a probability, which
    is the situation the project is about.
    """
    datasets = sorted(summary["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.0 * len(datasets), 4.2),
                             squeeze=False)
    calibrators = [c for c in ["raw", "platt", "isotonic", "beta"]
                   if c in set(summary["calibrator"])]

    for column, dataset in enumerate(datasets):
        ax = axes[0][column]
        chunk = summary[summary["dataset"] == dataset]
        for index, calibrator in enumerate(calibrators):
            cell = chunk[chunk["calibrator"] == calibrator]
            if cell.empty:
                continue
            ax.scatter(cell["ece_mean"], cell["roc_auc_mean"],
                       marker=MARKERS[index % len(MARKERS)], s=46,
                       color=f"C{index}", label=_label_calibrator(calibrator),
                       zorder=3)
            # Only the uncalibrated points are named. Labelling all four
            # treatments makes them collide wherever a model's variants
            # cluster, and the marker already identifies the treatment.
            if calibrator == "raw":
                for _, point in cell.iterrows():
                    ax.annotate(_short_model(point["model"]),
                                (point["ece_mean"], point["roc_auc_mean"]),
                                textcoords="offset points", xytext=(6, 4),
                                fontsize=7, color="0.25", zorder=4)
        ax.set_xlabel("Expected calibration error  (lower is better)")
        ax.set_ylabel("ROC AUC  (higher is better)")
        ax.set_title(dataset, fontsize=10)
        ax.legend(fontsize=7.5, loc="lower right")

    fig.suptitle("Discrimination against calibration", y=1.01, fontsize=11)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    LOGGER.info("wrote %s", out_path)
    return out_path


def decision_curves(predictions: pd.DataFrame, out_path: Path, *,
                    dataset: str | None = None, calibrator: str = "raw",
                    thresholds: np.ndarray | None = None) -> Path:
    """Net benefit against threshold probability, per model."""
    if dataset is not None:
        predictions = predictions[predictions["dataset"] == dataset]
    predictions = predictions[predictions["calibrator"] == calibrator]
    if predictions.empty:
        raise ValueError("no predictions to plot")
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.45, 45)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    models = _order_models(predictions["model"].unique())
    for index, model in enumerate(models):
        chunk = predictions[predictions["model"] == model]
        y = chunk["y_true"].to_numpy().astype(int)
        p = chunk["y_prob"].to_numpy()
        values = [metrics_mod.net_benefit(y, p, float(t)) for t in thresholds]
        ax.plot(thresholds, values, lw=1.5,
                linestyle=LINESTYLES[index % len(LINESTYLES)],
                color=f"C{index}", label=_label_model(model))

    y_all = predictions[predictions["model"] == models[0]]["y_true"].to_numpy().astype(int)
    treat_all = [metrics_mod.net_benefit_treat_all(y_all, float(t)) for t in thresholds]
    ax.plot(thresholds, treat_all, color="0.35", lw=1.2, ls="--", label="Treat all")
    ax.axhline(0.0, color="0.6", lw=1.0, label="Treat none")

    lower = min(0.0, float(np.nanmin(treat_all)))
    ax.set_ylim(max(lower, -0.08), None)
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    name = dataset or predictions["dataset"].iloc[0]
    ax.set_title(f"Decision curves ({_label_calibrator(calibrator)}): {name}",
                 fontsize=10)
    ax.legend(fontsize=7.5, loc="upper right")

    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    LOGGER.info("wrote %s", out_path)
    return out_path


def calibration_effect(results: pd.DataFrame, out_path: Path, *,
                       metric: str = "ece") -> Path:
    """Change in a metric caused by each calibration method, paired per fold.

    Bars below zero mean the method improved the metric. Bars above zero mean
    it made things worse, which recent work reports can happen for strong
    tabular models.
    """
    datasets = sorted(results["dataset"].unique())
    methods = [c for c in ["platt", "isotonic", "beta"]
               if c in set(results["calibrator"])]
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.4 * len(datasets), 4.0),
                             squeeze=False, sharey=True)

    for column, dataset in enumerate(datasets):
        ax = axes[0][column]
        chunk = results[results["dataset"] == dataset]
        models = _order_models(chunk["model"].unique())
        width = 0.8 / max(1, len(methods))

        for index, method in enumerate(methods):
            deltas, errors = [], []
            for model in models:
                treated = chunk[(chunk["model"] == model) &
                                (chunk["calibrator"] == method)
                                ].set_index(["seed", "fold"])[metric]
                raw = chunk[(chunk["model"] == model) &
                            (chunk["calibrator"] == "raw")
                            ].set_index(["seed", "fold"])[metric]
                shared = treated.index.intersection(raw.index)
                diff = (treated.loc[shared] - raw.loc[shared]).to_numpy()
                deltas.append(float(diff.mean()) if len(diff) else np.nan)
                errors.append(1.96 * float(diff.std(ddof=1)) / np.sqrt(len(diff))
                              if len(diff) > 1 else 0.0)
            positions = np.arange(len(models)) + (index - (len(methods) - 1) / 2) * width
            ax.bar(positions, deltas, width=width, yerr=errors, capsize=2.5,
                   color=f"C{index + 1}", label=_label_calibrator(method))

        ax.axhline(0, color="0.3", lw=1.0)
        ax.set_xticks(np.arange(len(models)))
        ax.set_xticklabels([_short_model(m) for m in models],
                           rotation=20, ha="right", fontsize=8)
        ax.set_title(dataset, fontsize=10)
        if column == 0:
            ax.set_ylabel(f"Change in {metric} vs uncalibrated\n(negative = improvement)")
        ax.legend(fontsize=7.5)

    fig.suptitle(f"Effect of post-hoc calibration on {metric.upper() if metric == 'ece' else metric}", y=1.02, fontsize=11)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    LOGGER.info("wrote %s", out_path)
    return out_path


def roc_curves(predictions: pd.DataFrame, out_path: Path, *, dataset: str,
               calibrator: str = "raw") -> Path:
    """Cross-validated ROC curves, one line per model family.

    Curves are computed on pooled out-of-fold predictions: every row is
    scored by the fold model that did not train on it, so the curve is an
    honest cross-validated estimate rather than an average of five optimistic
    within-fold curves. Recalibration is a monotone transform of the
    probabilities for Platt and beta, so these curves are identical across
    those calibrators by construction; that is a useful thing for a reader to
    be able to see, and it is why discrimination cannot detect a calibration
    problem.
    """
    from sklearn.metrics import roc_curve

    chunk = predictions[(predictions["dataset"] == dataset)
                        & (predictions["calibrator"] == calibrator)]
    if chunk.empty:
        raise ValueError(f"no predictions for {dataset} / {calibrator}")

    models = _order_models(chunk["model"].unique())
    fig, ax = plt.subplots(figsize=(5.0, 4.6))

    for i, model in enumerate(models):
        rows = chunk[chunk["model"] == model]
        y = rows["y_true"].to_numpy()
        p = rows["y_prob"].to_numpy()
        fpr, tpr, _ = roc_curve(y, p)
        auc = metrics_mod.evaluate(y, p)["roc_auc"]
        ax.plot(fpr, tpr, linestyle=LINESTYLES[i % len(LINESTYLES)],
                linewidth=1.6, label=f"{_short_model(model)} ({auc:.3f})")

    ax.plot([0, 1], [0, 1], color="0.6", linewidth=1.0, linestyle=(0, (1, 2)),
            label="Chance (0.500)")
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title(f"{dataset}: cross-validated ROC curves")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=8, title="AUROC", title_fontsize=8)

    fig.savefig(out_path)
    plt.close(fig)
    LOGGER.info("wrote %s", out_path.name)
    return out_path


def confusion_matrices(predictions: pd.DataFrame, out_path: Path, *,
                       dataset: str, threshold: float = 0.5,
                       calibrator: str = "raw") -> Path:
    """Confusion matrices at one threshold, one panel per model.

    Counts are pooled over out-of-fold predictions. Cells are shaded by row
    proportion rather than by count, because with a rare outcome the two
    actual-negative cells dominate every count-shaded matrix and the figure
    carries no information. The row proportions are sensitivity and
    specificity, which is what the panel is for.
    """
    chunk = predictions[(predictions["dataset"] == dataset)
                        & (predictions["calibrator"] == calibrator)]
    if chunk.empty:
        raise ValueError(f"no predictions for {dataset} / {calibrator}")

    models = _order_models(chunk["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(2.35 * len(models), 2.9))
    axes = np.atleast_1d(axes)

    for ax, model in zip(axes, models):
        rows = chunk[chunk["model"] == model]
        stats = metrics_mod.threshold_metrics(rows["y_true"].to_numpy(),
                                              rows["y_prob"].to_numpy(),
                                              threshold)
        counts = np.array([[stats["tn"], stats["fp"]],
                           [stats["fn"], stats["tp"]]])
        with np.errstate(invalid="ignore"):
            shaded = counts / counts.sum(axis=1, keepdims=True)
        shaded = np.nan_to_num(shaded)

        ax.imshow(shaded, cmap="Blues", vmin=0, vmax=1)
        for r in range(2):
            for c in range(2):
                ax.text(c, r, f"{int(counts[r, c]):,}\n{shaded[r, c]:.0%}",
                        ha="center", va="center", fontsize=8,
                        color="white" if shaded[r, c] > 0.5 else "black")
        ax.set_xticks([0, 1], ["Pred -", "Pred +"], fontsize=8)
        ax.set_yticks([0, 1], ["Actual -", "Actual +"], fontsize=8)
        sens = stats["sensitivity"]
        ax.set_title(f"{_short_model(model)}\nsens {sens:.2f}", fontsize=8.5)
        ax.grid(False)

    fig.suptitle(f"{dataset}: confusion matrices at threshold {threshold:g}",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    LOGGER.info("wrote %s", out_path.name)
    return out_path


def threshold_sensitivity(table: pd.DataFrame, out_path: Path, *,
                          dataset: str, calibrator: str = "raw",
                          prevalence: float | None = None) -> Path:
    """Accuracy, sensitivity and MCC against decision threshold.

    The figure for the imbalance argument: accuracy climbs towards the
    majority-class rate as the threshold rises while sensitivity collapses,
    so a model tuned to maximise accuracy on a 12% outcome learns to predict
    nobody. The threshold-free measures reported elsewhere have no analogue
    of this curve because they do not depend on a threshold.
    """
    chunk = table[(table["dataset"] == dataset)
                  & (table["calibrator"] == calibrator)]
    if chunk.empty:
        raise ValueError(f"no threshold metrics for {dataset} / {calibrator}")

    models = _order_models(chunk["model"].unique())
    panels = [("accuracy_mean", "Accuracy"),
              ("sensitivity_mean", "Sensitivity"),
              ("mcc_mean", "MCC")]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.3), sharex=True)

    for ax, (column, title) in zip(axes, panels):
        for i, model in enumerate(models):
            rows = chunk[chunk["model"] == model].sort_values("threshold")
            ax.plot(rows["threshold"], rows[column],
                    linestyle=LINESTYLES[i % len(LINESTYLES)],
                    marker=MARKERS[i % len(MARKERS)], markersize=4,
                    linewidth=1.5, label=_short_model(model))
        ax.set_xlabel("Decision threshold")
        ax.set_title(title, fontsize=10)

    # The outcome rate is the threshold at which "treat everyone above
    # average risk" sits, and the natural reference point for reading these
    # curves; the default 0.5 has no clinical meaning on a rare outcome.
    if prevalence is not None and np.isfinite(prevalence):
        for ax in axes:
            ax.axvline(prevalence, color="0.45", linewidth=1.0,
                       linestyle=(0, (1, 2)))
        axes[0].annotate(f"outcome rate {prevalence:.1%}",
                         xy=(prevalence, 0.04), xycoords=("data", "axes fraction"),
                         xytext=(4, 0), textcoords="offset points",
                         fontsize=7.5, color="0.35", rotation=90, va="bottom")

    axes[0].set_ylim(0, 1)
    axes[1].set_ylim(0, 1)
    axes[-1].legend(fontsize=8, loc="best")
    fig.suptitle(f"{dataset}: threshold-based measures depend on the threshold",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    LOGGER.info("wrote %s", out_path.name)
    return out_path


def feature_importance(table: pd.DataFrame, out_path: Path, *, dataset: str,
                       top_n: int = 15) -> Path:
    """Permutation importance for the tree models and the reference model.

    Permutation importance is used rather than a tree's built-in impurity
    importance, which is biased towards high-cardinality and continuous
    features and is not comparable across model families. The measure here is
    the drop in log loss when one column is shuffled, so it is on the same
    scale for every model and in the same units as the study's primary
    measure.
    """
    chunk = table[table["dataset"] == dataset]
    if chunk.empty:
        raise ValueError(f"no importances for {dataset}")

    models = _order_models(chunk["model"].unique())
    order = (chunk.groupby("feature")["importance_mean"].mean()
             .sort_values(ascending=False).head(top_n).index.tolist())

    # Shared x as well as y: with independent scales a model that relies on
    # nothing in particular draws the same picture as one that relies heavily
    # on a single variable, and the comparison across families is the point
    # of putting the panels side by side.
    fig, axes = plt.subplots(1, len(models), figsize=(3.0 * len(models), 4.6),
                             sharey=True, sharex=True)
    axes = np.atleast_1d(axes)
    positions = np.arange(len(order))[::-1]

    for ax, model in zip(axes, models):
        rows = chunk[chunk["model"] == model].set_index("feature")
        means = [rows["importance_mean"].get(f, 0.0) for f in order]
        errors = [rows["importance_std"].get(f, 0.0) for f in order]
        ax.barh(positions, means, xerr=errors, height=0.7,
                color="#4C72B0", alpha=0.85,
                error_kw={"elinewidth": 0.8, "ecolor": "0.4"})
        ax.axvline(0, color="0.5", linewidth=0.8)
        ax.set_title(_short_model(model), fontsize=9.5)
        ax.set_xlabel("Increase in log loss")

    axes[0].set_yticks(positions, order, fontsize=8)
    fig.suptitle(f"{dataset}: permutation importance (top {len(order)})",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    LOGGER.info("wrote %s", out_path.name)
    return out_path


def learning_curves(table: pd.DataFrame, out_path: Path, *, dataset: str) -> Path:
    """Log loss against training-set size, training and validation.

    Included to show whether the sample size is the binding constraint. A
    validation curve still falling at the full sample size means more data
    would help; a flat one means the limit is the features or the model
    class, not the number of rows. The gap between the two curves is the
    overfitting that regularisation and tuning are there to control.
    """
    chunk = table[table["dataset"] == dataset]
    if chunk.empty:
        raise ValueError(f"no learning curve for {dataset}")

    models = _order_models(chunk["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(2.9 * len(models), 3.3),
                             sharey=True)
    axes = np.atleast_1d(axes)

    for ax, model in zip(axes, models):
        rows = chunk[chunk["model"] == model].sort_values("n_train")
        ax.plot(rows["n_train"], rows["train_log_loss"], linestyle="--",
                marker="o", markersize=3.5, linewidth=1.4, label="Training")
        ax.plot(rows["n_train"], rows["valid_log_loss"], linestyle="-",
                marker="s", markersize=3.5, linewidth=1.4, label="Validation")
        ax.fill_between(rows["n_train"],
                        rows["valid_log_loss"] - rows["valid_log_loss_std"],
                        rows["valid_log_loss"] + rows["valid_log_loss_std"],
                        alpha=0.15, color="#DD8452")
        ax.set_title(_short_model(model), fontsize=9.5)
        ax.set_xlabel("Training rows")

    axes[0].set_ylabel("Log loss (lower is better)")
    axes[-1].legend(fontsize=8)
    fig.suptitle(f"{dataset}: learning curves", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    LOGGER.info("wrote %s", out_path.name)
    return out_path
