"""Performance measures.

The primary measure set follows the guidance of Van Calster et al. (Lancet
Digital Health, 2025), which recommends reporting discrimination, calibration
and clinical utility together, and classifies accuracy and F1 as improper
scoring rules for clinically relevant decision thresholds.

Five groups are reported:

Discrimination   ROC AUC, average precision (PR AUC).
Calibration      expected calibration error, Brier score, calibration slope
                 and intercept, and reliability-curve points.
Overall          log loss, a proper scoring rule combining both.
Clinical utility net benefit by decision curve analysis.
Threshold-based  the confusion matrix and the measures derived from it:
                 accuracy, sensitivity/recall, specificity, PPV/precision,
                 NPV, F1 and MCC.

The threshold-based group is reported *because* it is conventional, not
because it is sound. Every measure in it requires a decision threshold to be
chosen before the model is evaluated, so a single model yields different
verdicts at different thresholds while its probabilities have not changed.
Reporting the group across several thresholds, including the default 0.5 that
most software applies silently, makes that dependence visible rather than
hiding it: see ``threshold_metrics`` and the RQ5 table. The primary
conclusions of this study rest on the threshold-free measures above.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)

_EPS = 1e-12


def _prepare(y_true, y_prob) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true).ravel().astype(int)
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), _EPS, 1 - _EPS)
    if y.shape != p.shape:
        raise ValueError(f"shape mismatch: y {y.shape} vs p {p.shape}")
    return y, p


def expected_calibration_error(y_true, y_prob, *, n_bins: int = 10,
                               strategy: str = "quantile") -> float:
    """Weighted mean gap between predicted probability and observed rate.

    ``strategy="quantile"`` uses equal-frequency bins, which is the default
    here: with a rare outcome, equal-width bins leave most upper bins nearly
    empty and the resulting estimate is dominated by noise.
    """
    y, p = _prepare(y_true, y_prob)
    if strategy == "quantile":
        quantiles = np.linspace(0, 1, n_bins + 1)
        edges = np.unique(np.quantile(p, quantiles))
    elif strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    else:
        raise ValueError(f"unknown binning strategy {strategy!r}")

    if len(edges) < 2:
        return float(abs(p.mean() - y.mean()))

    indices = np.digitize(p, edges[1:-1], right=False)
    total = 0.0
    for b in range(len(edges) - 1):
        mask = indices == b
        if not mask.any():
            continue
        total += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(total)


def reliability_curve(y_true, y_prob, *, n_bins: int = 10,
                      strategy: str = "quantile") -> dict[str, np.ndarray]:
    """Points for a reliability diagram: mean predicted vs observed per bin."""
    y, p = _prepare(y_true, y_prob)
    if strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)

    if len(edges) < 2:
        return {"predicted": np.array([p.mean()]), "observed": np.array([y.mean()]),
                "count": np.array([len(y)])}

    indices = np.digitize(p, edges[1:-1], right=False)
    predicted, observed, counts = [], [], []
    for b in range(len(edges) - 1):
        mask = indices == b
        if not mask.any():
            continue
        predicted.append(p[mask].mean())
        observed.append(y[mask].mean())
        counts.append(int(mask.sum()))
    return {
        "predicted": np.asarray(predicted),
        "observed": np.asarray(observed),
        "count": np.asarray(counts),
    }


def calibration_slope_intercept(y_true, y_prob) -> tuple[float, float]:
    """Calibration slope and calibration-in-the-large intercept.

    The slope is the coefficient from a logistic regression of the outcome on
    the logit of the predicted probability; 1.0 is perfect, below 1 means
    predictions are too extreme. The intercept comes from a model with the
    slope fixed at 1, so it measures systematic over- or under-prediction;
    0.0 is perfect. These are the two summaries the clinical prediction
    literature expects alongside a calibration plot.
    """
    y, p = _prepare(y_true, y_prob)
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")

    logit = np.log(p / (1 - p))
    slope_model = LogisticRegression(C=1e10, solver="lbfgs", max_iter=5000)
    slope_model.fit(logit.reshape(-1, 1), y)
    slope = float(slope_model.coef_[0][0])

    # Intercept with the slope constrained to 1: solve for the shift a that
    # makes mean(sigmoid(a + logit)) match the observed event rate.
    target = y.mean()
    lo, hi = -20.0, 20.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if np.mean(1 / (1 + np.exp(-(mid + logit)))) < target:
            lo = mid
        else:
            hi = mid
    intercept = float((lo + hi) / 2)
    return slope, intercept


def net_benefit(y_true, y_prob, threshold: float) -> float:
    """Net benefit at one decision threshold (Vickers' decision curve analysis).

    net benefit = TP/n - (FP/n) * (pt / (1 - pt))

    The weight converts false positives into true-positive equivalents using
    the odds implied by the threshold, so the measure is on the scale of
    "true positives per patient" and can be compared against the default
    strategies of treating everyone or treating no one.
    """
    y, p = _prepare(y_true, y_prob)
    if not 0 < threshold < 1:
        raise ValueError("threshold must lie strictly between 0 and 1")
    n = len(y)
    predicted_positive = p >= threshold
    tp = int(np.sum(predicted_positive & (y == 1)))
    fp = int(np.sum(predicted_positive & (y == 0)))
    weight = threshold / (1 - threshold)
    return float(tp / n - (fp / n) * weight)


def net_benefit_treat_all(y_true, threshold: float) -> float:
    """Net benefit of treating every patient, the reference strategy."""
    y = np.asarray(y_true).ravel().astype(int)
    prevalence = y.mean()
    weight = threshold / (1 - threshold)
    return float(prevalence - (1 - prevalence) * weight)


def threshold_metrics(y_true, y_prob, threshold: float) -> dict[str, float]:
    """The confusion matrix at one threshold and everything derived from it.

    Included because the course rubric and most of the applied literature
    expect them, and because showing the same model judged differently at
    different thresholds is the clearest argument for threshold-free
    evaluation. Under class imbalance, accuracy at the default threshold of
    0.5 is close to the majority-class rate for every model, which is exactly
    why it should not be used to choose between them.

    Returns counts plus accuracy, sensitivity (recall), specificity, PPV
    (precision), NPV, F1 and MCC. Rates with an empty denominator are nan,
    not zero: no prediction was made, which is different from making a wrong
    one.
    """
    y, p = _prepare(y_true, y_prob)
    if not 0 < threshold < 1:
        raise ValueError("threshold must lie strictly between 0 and 1")

    predicted = p >= threshold
    tp = int(np.sum(predicted & (y == 1)))
    fp = int(np.sum(predicted & (y == 0)))
    tn = int(np.sum(~predicted & (y == 0)))
    fn = int(np.sum(~predicted & (y == 1)))

    def _ratio(numerator: int, denominator: int) -> float:
        return float("nan") if denominator == 0 else numerator / denominator

    sensitivity = _ratio(tp, tp + fn)
    precision = _ratio(tp, tp + fp)
    if np.isnan(sensitivity) or np.isnan(precision) or (precision + sensitivity) == 0:
        f1 = float("nan") if np.isnan(sensitivity) or np.isnan(precision) else 0.0
    else:
        f1 = 2 * precision * sensitivity / (precision + sensitivity)

    # matthews_corrcoef returns 0.0 for a degenerate confusion matrix; nan is
    # the honest value, since the coefficient is undefined there.
    if len(np.unique(y)) < 2 or len(np.unique(predicted)) < 2:
        mcc = float("nan")
    else:
        mcc = float(matthews_corrcoef(y, predicted.astype(int)))

    return {
        "threshold": float(threshold),
        "tp": float(tp), "fp": float(fp), "tn": float(tn), "fn": float(fn),
        "predicted_positive_rate": float(predicted.mean()),
        "accuracy": _ratio(tp + tn, len(y)),
        "sensitivity": sensitivity,
        "specificity": _ratio(tn, tn + fp),
        "precision": precision,
        "npv": _ratio(tn, tn + fn),
        "f1": f1,
        "mcc": mcc,
    }


def ece_null_distribution(y_prob, *, n_sim: int = 500, n_bins: int = 10,
                          strategy: str = "quantile",
                          seed: int = 0) -> np.ndarray:
    """ECE values obtainable by a *perfectly calibrated* model, by simulation.

    Expected calibration error is a biased estimate: with finite data, bin
    frequencies differ from bin probabilities by chance alone, so even a model
    whose probabilities are exactly right reports a positive ECE. The size of
    that floor depends on the sample size, the number of bins and the spread
    of the predictions, so it cannot be quoted as a constant.

    This takes the predictions as given, treats them as if they were the true
    probabilities, draws outcomes from them, and measures the ECE that
    results. The returned distribution is what ECE looks like when there is
    nothing wrong with the model. An observed ECE inside it is not evidence
    of miscalibration, however small or large the number looks in isolation.
    """
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), _EPS, 1 - _EPS)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_sim, dtype=float)
    for i in range(n_sim):
        y_sim = rng.binomial(1, p)
        draws[i] = expected_calibration_error(y_sim, p, n_bins=n_bins,
                                              strategy=strategy)
    return draws


def evaluate(y_true, y_prob, *, n_bins: int = 10, strategy: str = "quantile",
             thresholds: list[float] | None = None) -> dict[str, float]:
    """Compute every reported measure for one set of predictions."""
    y, p = _prepare(y_true, y_prob)
    single_class = len(np.unique(y)) < 2

    slope, intercept = calibration_slope_intercept(y, p)
    out: dict[str, float] = {
        "n": float(len(y)),
        "prevalence": float(y.mean()),
        "roc_auc": float("nan") if single_class else float(roc_auc_score(y, p)),
        "pr_auc": float("nan") if single_class else float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p, n_bins=n_bins, strategy=strategy),
        "calibration_slope": slope,
        "calibration_intercept": intercept,
        "mean_predicted": float(p.mean()),
    }

    for threshold in (thresholds or []):
        key = f"net_benefit_{threshold:.2f}".replace(".", "p")
        out[key] = net_benefit(y, p, threshold)
        out[f"{key}_treat_all"] = net_benefit_treat_all(y, threshold)

    return out


#: Measures where a lower value is better; everything else is higher-is-better.
LOWER_IS_BETTER = {"log_loss", "brier", "ece"}

#: Measures whose ideal value is a specific number rather than an extreme.
IDEAL_VALUES = {"calibration_slope": 1.0, "calibration_intercept": 0.0}
