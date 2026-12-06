"""Statistical comparison and summary tables.

Comparisons are paired on (seed, fold): every configuration saw exactly the
same rows in the same folds, so the matched structure is used rather than
treating the estimates as independent samples. Differences are tested with the
Wilcoxon signed-rank test and p-values are corrected by the Holm method within
each family of comparisons, not across all of them at once.

Effect sizes with 95% confidence intervals are the primary reported quantity.
With a few thousand rows per dataset the intervals are informative, but they
are reported for every comparison regardless of significance, because a
difference in expected calibration error of 0.002 is not interesting however
small its p-value.
"""

from __future__ import annotations

import itertools
import logging

import numpy as np
import pandas as pd
from scipy import stats

from .metrics import (
    IDEAL_VALUES,
    LOWER_IS_BETTER,
    ece_null_distribution,
    expected_calibration_error,
    threshold_metrics,
)

LOGGER = logging.getLogger(__name__)

PAIR_KEYS = ["seed", "fold"]


def summarize(results: pd.DataFrame, metrics: list[str] | None = None) -> pd.DataFrame:
    """Mean, standard deviation and 95% interval per configuration."""
    metrics = metrics or _default_metrics(results)
    groups = ["dataset", "model", "calibrator"]
    rows = []
    for keys, chunk in results.groupby(groups, sort=False):
        row = dict(zip(groups, keys))
        row["n_estimates"] = len(chunk)
        for metric in metrics:
            if metric not in chunk:
                continue
            values = chunk[metric].dropna().to_numpy()
            if len(values) == 0:
                continue
            mean = float(values.mean())
            sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            half = 1.96 * sd / np.sqrt(len(values)) if len(values) > 1 else 0.0
            row[f"{metric}_mean"] = mean
            row[f"{metric}_sd"] = sd
            row[f"{metric}_lo"] = mean - half
            row[f"{metric}_hi"] = mean + half
        rows.append(row)
    return pd.DataFrame(rows)


def _default_metrics(results: pd.DataFrame) -> list[str]:
    preferred = ["roc_auc", "pr_auc", "ece", "brier", "log_loss",
                 "calibration_slope", "calibration_intercept"]
    return [m for m in preferred if m in results.columns]


def _paired(results: pd.DataFrame, metric: str,
            left: dict, right: dict) -> tuple[np.ndarray, np.ndarray]:
    """Extract two matched vectors of per-fold estimates."""
    def select(spec: dict) -> pd.DataFrame:
        mask = pd.Series(True, index=results.index)
        for key, value in spec.items():
            mask &= results[key] == value
        return results[mask].set_index(PAIR_KEYS)[metric]

    a, b = select(left), select(right)
    shared = a.index.intersection(b.index)
    return a.loc[shared].to_numpy(), b.loc[shared].to_numpy()


def compare(results: pd.DataFrame, metric: str, left: dict, right: dict,
            *, label: str = "") -> dict:
    """One paired comparison, reported as an effect size and a p-value.

    ``left`` and ``right`` are dicts of column filters, e.g.
    ``{"model": "gradient_boosting", "calibrator": "raw"}``.
    """
    a, b = _paired(results, metric, left, right)
    if len(a) < 3:
        return {"comparison": label, "metric": metric, "n_pairs": len(a),
                "mean_diff": np.nan, "ci_lo": np.nan, "ci_hi": np.nan,
                "p_value": np.nan, "better": "insufficient data",
                "underpowered": True}

    diff = a - b
    mean_diff = float(diff.mean())
    sd = float(diff.std(ddof=1))
    half = 1.96 * sd / np.sqrt(len(diff)) if sd > 0 else 0.0

    if np.allclose(diff, 0):
        p_value = 1.0
    else:
        with np.errstate(all="ignore"):
            try:
                p_value = float(stats.wilcoxon(a, b, zero_method="wilcox").pvalue)
            except ValueError:
                p_value = 1.0

    # The signed-rank test on n pairs cannot produce a p-value below 2^-n
    # however large the effect, so with very few folds a real difference can
    # never reach significance. Flagging it stops a quick-profile run being
    # read as evidence of no difference.
    min_achievable = 2.0 ** -len(diff)
    underpowered = bool(min_achievable > 0.05 / 4)

    if metric in IDEAL_VALUES:
        ideal = IDEAL_VALUES[metric]
        better = "left" if abs(a.mean() - ideal) < abs(b.mean() - ideal) else "right"
    elif metric in LOWER_IS_BETTER:
        better = "left" if mean_diff < 0 else "right"
    else:
        better = "left" if mean_diff > 0 else "right"

    practical = PRACTICAL_THRESHOLDS.get(metric)
    return {
        "comparison": label,
        "metric": metric,
        "n_pairs": int(len(diff)),
        "left_mean": float(a.mean()),
        "right_mean": float(b.mean()),
        "mean_diff": mean_diff,
        "ci_lo": mean_diff - half,
        "ci_hi": mean_diff + half,
        "p_value": p_value,
        "better": better,
        "underpowered": underpowered,
        "practical_threshold": np.nan if practical is None else float(practical),
        "exceeds_practical": (bool(abs(mean_diff) >= practical)
                              if practical is not None else True),
    }


#: Smallest difference in each metric worth calling a difference, fixed before
#: the results were seen. With 50 paired folds and tens of thousands of rows,
#: the signed-rank test detects differences far below the size that would
#: change a clinical decision, so "significant" and "meaningful" come apart.
#: 0.01 AUROC is the figure commonly used in the clinical prediction
#: literature as the smallest improvement worth acting on; the calibration
#: entries are set to the measurement floor established in RQ6. Override via
#: analysis.practical_thresholds in config/experiment.yaml and say so in the
#: report if you do.
PRACTICAL_THRESHOLDS = {
    "roc_auc": 0.01,
    "pr_auc": 0.01,
    "ece": 0.005,
    "brier": 0.005,
    "log_loss": 0.01,
    "calibration_slope": 0.05,
    "calibration_intercept": 0.05,
}


def holm(p_values: list[float], alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Holm-Bonferroni correction. Returns (adjusted p-values, reject flags)."""
    p = np.asarray(p_values, dtype=float)
    valid = ~np.isnan(p)
    adjusted = np.full_like(p, np.nan)
    reject = np.zeros_like(p, dtype=bool)
    if not valid.any():
        return adjusted, reject

    idx = np.flatnonzero(valid)
    order = idx[np.argsort(p[idx])]
    m = len(order)
    running = 0.0
    for rank, position in enumerate(order):
        scaled = min(1.0, (m - rank) * p[position])
        running = max(running, scaled)   # enforce monotonicity
        adjusted[position] = running
    reject[valid] = adjusted[valid] <= alpha
    return adjusted, reject


def _finalize(rows: list[dict], alpha: float) -> pd.DataFrame:
    """Apply Holm correction within each (dataset, metric, family) group."""
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    frame["p_adjusted"] = np.nan
    frame["significant"] = False
    for _, group in frame.groupby(["dataset", "metric", "family"], sort=False):
        adjusted, reject = holm(group["p_value"].tolist(), alpha=alpha)
        frame.loc[group.index, "p_adjusted"] = adjusted
        frame.loc[group.index, "significant"] = reject
    return frame


def rq1_models_vs_reference(results: pd.DataFrame, *, reference: str = "logistic_regression",
                            calibrator: str = "raw", alpha: float = 0.05) -> pd.DataFrame:
    """RQ1: each model family against the clinical reference, on discrimination."""
    rows = []
    for dataset in results["dataset"].unique():
        subset = results[results["dataset"] == dataset]
        models = [m for m in subset["model"].unique() if m != reference]
        for metric in ("roc_auc", "pr_auc"):
            if metric not in subset.columns:
                continue
            for model in models:
                rows.append({
                    "dataset": dataset, "family": "rq1",
                    **compare(subset, metric,
                              {"model": model, "calibrator": calibrator},
                              {"model": reference, "calibrator": calibrator},
                              label=f"{model} vs {reference}"),
                })
    return _finalize(rows, alpha)


def rq2_raw_calibration(results: pd.DataFrame, *,
                        reference: str = "logistic_regression",
                        alpha: float = 0.05) -> pd.DataFrame:
    """RQ2: raw calibration of each family against the reference."""
    rows = []
    for dataset in results["dataset"].unique():
        subset = results[(results["dataset"] == dataset) &
                         (results["calibrator"] == "raw")]
        models = [m for m in subset["model"].unique() if m != reference]
        for metric in ("ece", "brier", "calibration_slope"):
            if metric not in subset.columns:
                continue
            for model in models:
                rows.append({
                    "dataset": dataset, "family": "rq2",
                    **compare(subset, metric, {"model": model}, {"model": reference},
                              label=f"{model} vs {reference} (uncalibrated)"),
                })
    return _finalize(rows, alpha)


def rq3_calibrators(results: pd.DataFrame, *, baseline: str = "raw",
                    alpha: float = 0.05) -> pd.DataFrame:
    """RQ3: each calibration method against the uncorrected baseline, per model.

    This is the comparison that tests the recent finding that Platt scaling and
    isotonic regression can worsen proper scores for strong tabular models.
    """
    rows = []
    for dataset in results["dataset"].unique():
        subset = results[results["dataset"] == dataset]
        others = [c for c in subset["calibrator"].unique() if c != baseline]
        for metric in ("ece", "brier", "log_loss", "roc_auc"):
            if metric not in subset.columns:
                continue
            for model in subset["model"].unique():
                for calibrator in others:
                    rows.append({
                        "dataset": dataset, "family": f"rq3_{model}",
                        **compare(subset, metric,
                                  {"model": model, "calibrator": calibrator},
                                  {"model": model, "calibrator": baseline},
                                  label=f"{model}: {calibrator} vs {baseline}"),
                    })
    return _finalize(rows, alpha)


def rq3_between_calibrators(results: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """RQ3b: calibration methods against each other, per model."""
    rows = []
    for dataset in results["dataset"].unique():
        subset = results[results["dataset"] == dataset]
        methods = [c for c in subset["calibrator"].unique() if c != "raw"]
        for metric in ("ece", "brier", "log_loss"):
            if metric not in subset.columns:
                continue
            for model in subset["model"].unique():
                for left, right in itertools.combinations(sorted(methods), 2):
                    rows.append({
                        "dataset": dataset, "family": f"rq3b_{model}",
                        **compare(subset, metric,
                                  {"model": model, "calibrator": left},
                                  {"model": model, "calibrator": right},
                                  label=f"{model}: {left} vs {right}"),
                    })
    return _finalize(rows, alpha)


def rq4_best_configurations(results: pd.DataFrame, *, top: int = 5) -> pd.DataFrame:
    """RQ4: rank configurations on joint discrimination and calibration.

    Ranked by mean log loss, which is a proper scoring rule and therefore
    penalizes both poor ranking and poor calibration in one number. AUROC and
    ECE are shown alongside so the trade-off is visible rather than hidden
    inside a composite score.
    """
    summary = summarize(results)
    frames = []
    for dataset, chunk in summary.groupby("dataset", sort=False):
        ordered = chunk.sort_values("log_loss_mean").head(top).copy()
        ordered["rank"] = range(1, len(ordered) + 1)
        frames.append(ordered)
    columns = ["dataset", "rank", "model", "calibrator", "log_loss_mean",
               "roc_auc_mean", "roc_auc_lo", "roc_auc_hi",
               "ece_mean", "ece_lo", "ece_hi",
               "brier_mean", "calibration_slope_mean"]
    out = pd.concat(frames, ignore_index=True)
    return out[[c for c in columns if c in out.columns]]


def rq5_threshold_metrics(predictions: pd.DataFrame, *,
                          thresholds: list[float] | None = None) -> pd.DataFrame:
    """Confusion-matrix measures per threshold, averaged over folds.

    The point of the table is the spread down the threshold column. Accuracy
    at 0.5 is near the majority-class rate for every model while sensitivity
    is near zero, which is the concrete form of the warning against judging
    an imbalanced problem by accuracy. The threshold-free measures elsewhere
    in this study do not move when the threshold does, because they do not
    use one.
    """
    thresholds = thresholds or [0.05, 0.10, 0.20, 0.50]
    group_keys = ["dataset", "model", "calibrator", "seed", "fold"]

    rows: list[dict] = []
    for keys, chunk in predictions.groupby(group_keys, sort=False):
        base = dict(zip(group_keys, keys))
        for threshold in thresholds:
            row = dict(base)
            row.update(threshold_metrics(chunk["y_true"].to_numpy(),
                                         chunk["y_prob"].to_numpy(), threshold))
            rows.append(row)

    per_fold = pd.DataFrame(rows)
    measures = ["accuracy", "sensitivity", "specificity", "precision", "npv",
                "f1", "mcc", "predicted_positive_rate", "tp", "fp", "tn", "fn"]
    aggregated = (per_fold
                  .groupby(["dataset", "model", "calibrator", "threshold"],
                           as_index=False)[measures]
                  .agg(["mean", "std"]))
    aggregated.columns = ["_".join(c).rstrip("_") if isinstance(c, tuple) else c
                          for c in aggregated.columns]
    return aggregated.reset_index(drop=True)


def rq6_calibration_floor(predictions: pd.DataFrame, *, n_bins: int = 10,
                          strategy: str = "quantile", n_sim: int = 200,
                          seed: int = 0) -> pd.DataFrame:
    """Observed ECE against the ECE a perfectly calibrated model would show.

    Expected calibration error is positive even when nothing is wrong, by an
    amount that grows as folds get smaller. Without this comparison an ECE of
    0.02 on a 1,200-row fold reads as miscalibration when it is the best any
    model could score. For each configuration this simulates outcomes from
    the model's own predictions and reports where the observed value falls in
    the resulting null distribution.

    ``within_floor`` marks configurations whose ECE is not distinguishable
    from perfect calibration at this sample size. Differences between two
    such configurations should not be reported as calibration differences.
    """
    group_keys = ["dataset", "model", "calibrator", "seed", "fold"]
    rows: list[dict] = []
    for i, (keys, chunk) in enumerate(predictions.groupby(group_keys, sort=False)):
        y = chunk["y_true"].to_numpy()
        p = chunk["y_prob"].to_numpy()
        null = ece_null_distribution(p, n_sim=n_sim, n_bins=n_bins,
                                     strategy=strategy, seed=seed + i)
        observed = expected_calibration_error(y, p, n_bins=n_bins,
                                              strategy=strategy)
        row = dict(zip(group_keys, keys))
        row.update({
            "n": int(len(y)),
            # A model emitting only a handful of distinct probabilities has an
            # almost degenerate null: an unpruned tree predicting 0 or 1 with
            # certainty has a floor of zero, because a model claiming
            # certainty should be right every time. Low counts here explain
            # an unusually small floor; they are not an error.
            "n_distinct": int(len(np.unique(np.round(p, 6)))),
            "ece_observed": observed,
            "ece_floor_median": float(np.median(null)),
            "ece_floor_p95": float(np.quantile(null, 0.95)),
            "percentile_in_null": float((null < observed).mean()),
        })
        rows.append(row)

    per_fold = pd.DataFrame(rows)
    out = (per_fold
           .groupby(["dataset", "model", "calibrator"], as_index=False)
           .agg(n=("n", "mean"),
                n_distinct=("n_distinct", "mean"),
                ece_observed=("ece_observed", "mean"),
                ece_floor_median=("ece_floor_median", "mean"),
                ece_floor_p95=("ece_floor_p95", "mean"),
                percentile_in_null=("percentile_in_null", "mean")))
    out["within_floor"] = out["ece_observed"] <= out["ece_floor_p95"]
    out["excess_over_floor"] = out["ece_observed"] - out["ece_floor_median"]
    return out.sort_values(["dataset", "ece_observed"]).reset_index(drop=True)


def run_all(results: pd.DataFrame, *, alpha: float = 0.05,
            predictions: pd.DataFrame | None = None,
            thresholds: list[float] | None = None,
            n_bins: int = 10, strategy: str = "quantile",
            floor_sims: int = 200) -> dict[str, pd.DataFrame]:
    """Every pre-specified analysis, keyed by research question.

    RQ1-RQ4 come from the per-fold metric table. RQ5 and RQ6 need the saved
    predictions themselves and are skipped when those are not available.
    """
    tables = {
        "summary": summarize(results),
        "rq1_discrimination": rq1_models_vs_reference(results, alpha=alpha),
        "rq2_raw_calibration": rq2_raw_calibration(results, alpha=alpha),
        "rq3_calibration_vs_raw": rq3_calibrators(results, alpha=alpha),
        "rq3b_between_calibrators": rq3_between_calibrators(results, alpha=alpha),
        "rq4_best": rq4_best_configurations(results),
    }
    if predictions is not None and not predictions.empty:
        LOGGER.info("computing threshold metrics (RQ5)")
        tables["rq5_threshold_metrics"] = rq5_threshold_metrics(
            predictions, thresholds=thresholds)
        LOGGER.info("simulating the calibration floor (RQ6, %d draws)", floor_sims)
        tables["rq6_calibration_floor"] = rq6_calibration_floor(
            predictions, n_bins=n_bins, strategy=strategy, n_sim=floor_sims)
    return tables
