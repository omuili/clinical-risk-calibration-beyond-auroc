"""Metric tests with known answers.

Metrics are easy to get subtly wrong -- a flipped sign, a misaligned column, a
bin edge off by one -- and such errors do not raise, they just produce
plausible numbers. These tests use cases where the correct answer is known in
advance.

The synthetic generator exposes each record's true event probability, so
feeding the true probabilities in must yield near-perfect calibration. That is
a check no real dataset can provide.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from calib import calibration as calib_mod
from calib import metrics as m
from calib.data import synthetic


@pytest.fixture(scope="module")
def truth():
    dataset, true_prob = synthetic.make_clinical_like(
        20000, seed=11, return_true_prob=True)
    return dataset.y, true_prob


def test_true_probabilities_are_calibrated(truth):
    y, p = truth
    scores = m.evaluate(y, p)
    assert scores["ece"] < 0.015, f"ECE {scores['ece']:.4f} too high for true probs"
    assert 0.9 < scores["calibration_slope"] < 1.1
    assert abs(scores["calibration_intercept"]) < 0.12


def test_overconfidence_lowers_the_calibration_slope(truth):
    y, p = truth
    logit = np.log(p / (1 - p))
    sharpened = 1 / (1 + np.exp(-1.8 * logit))
    assert m.calibration_slope_intercept(y, sharpened)[0] < 0.95
    assert m.expected_calibration_error(y, sharpened) > m.expected_calibration_error(y, p)


def test_underconfidence_raises_the_calibration_slope(truth):
    y, p = truth
    logit = np.log(p / (1 - p))
    flattened = 1 / (1 + np.exp(-0.5 * logit))
    assert m.calibration_slope_intercept(y, flattened)[0] > 1.05


def test_systematic_overprediction_gives_a_negative_intercept(truth):
    y, p = truth
    shifted = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + 1.0)))
    assert m.calibration_slope_intercept(y, shifted)[1] < -0.5


def test_auc_is_invariant_under_monotone_transforms(truth):
    y, p = truth
    transformed = p ** 3
    assert abs(m.evaluate(y, p)["roc_auc"] - m.evaluate(y, transformed)["roc_auc"]) < 1e-9


def test_ece_is_zero_for_a_constant_predictor_at_prevalence():
    y = np.array([0] * 700 + [1] * 300)
    p = np.full(1000, 0.3)
    assert m.expected_calibration_error(y, p) < 1e-9


def test_perfect_ranking_gives_auc_one():
    dataset = synthetic.make_separable(3000, seed=5)
    y = dataset.y
    p = np.where(y == 1, 0.9, 0.1)
    assert m.evaluate(y, p)["roc_auc"] == pytest.approx(1.0)


def test_net_benefit_matches_the_formula():
    # Eight records, four positive. At threshold 0.2 the weight is 0.25.
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.1, 0.6, 0.1, 0.1, 0.1])
    # Predicted positive at >= 0.2: three true positives, one false positive.
    expected = 3 / 8 - (1 / 8) * (0.2 / 0.8)
    assert m.net_benefit(y, p, 0.2) == pytest.approx(expected)


def test_net_benefit_of_treating_all_equals_prevalence_at_zero_threshold():
    y = np.array([1] * 200 + [0] * 800)
    value = m.net_benefit_treat_all(y, 1e-9)
    assert value == pytest.approx(0.2, abs=1e-6)


def test_net_benefit_rejects_invalid_thresholds():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.2, 0.8, 0.3, 0.7])
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            m.net_benefit(y, p, bad)


def test_quantile_bins_beat_uniform_bins_on_rare_outcomes(truth):
    """With a rare outcome, uniform bins leave upper bins nearly empty."""
    y, p = truth
    curve_q = m.reliability_curve(y, p, n_bins=10, strategy="quantile")
    curve_u = m.reliability_curve(y, p, n_bins=10, strategy="uniform")
    assert curve_q["count"].min() > curve_u["count"].min()


def test_evaluate_handles_a_single_class_without_raising():
    y = np.zeros(100, dtype=int)
    p = np.full(100, 0.1)
    scores = m.evaluate(y, p, thresholds=[0.2])
    assert np.isnan(scores["roc_auc"])
    assert not np.isnan(scores["brier"])


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError):
        m.evaluate(np.array([0, 1, 0]), np.array([0.1, 0.9]))


@pytest.mark.parametrize("name", calib_mod.available())
def test_every_calibrator_returns_valid_probabilities(name, truth):
    y, p = truth
    distorted = 1 / (1 + np.exp(-2.0 * np.log(p / (1 - p))))
    calibrator = calib_mod.get(name).fit(distorted[:10000], y[:10000])
    out = calibrator.transform(distorted[10000:])
    assert out.shape == distorted[10000:].shape
    assert ((out >= 0) & (out <= 1)).all()
    assert not np.isnan(out).any()


@pytest.mark.parametrize("name", ["platt", "isotonic", "beta"])
def test_calibrators_improve_a_distorted_score(name, truth):
    y, p = truth
    distorted = 1 / (1 + np.exp(-2.0 * np.log(p / (1 - p))))
    before = m.expected_calibration_error(y[10000:], distorted[10000:])
    calibrator = calib_mod.get(name).fit(distorted[:10000], y[:10000])
    after = m.expected_calibration_error(y[10000:], calibrator.transform(distorted[10000:]))
    assert after < before, f"{name} made calibration worse: {before:.4f} -> {after:.4f}"


@pytest.mark.parametrize("name", calib_mod.available())
def test_calibrators_survive_a_single_class_calibration_split(name):
    """A degenerate calibration split must not raise."""
    p = np.linspace(0.05, 0.95, 50)
    y = np.zeros(50, dtype=int)
    out = calib_mod.get(name).fit(p, y).transform(p)
    assert ((out >= 0) & (out <= 1)).all()
    assert not np.isnan(out).any()


def test_calibration_preserves_ranking_for_monotone_methods(truth):
    """Platt, isotonic and beta maps are monotone, so AUC must not fall."""
    y, p = truth
    distorted = 1 / (1 + np.exp(-2.0 * np.log(p / (1 - p))))
    base_auc = m.evaluate(y[10000:], distorted[10000:])["roc_auc"]
    for name in ("platt", "beta"):
        calibrator = calib_mod.get(name).fit(distorted[:10000], y[:10000])
        auc = m.evaluate(y[10000:], calibrator.transform(distorted[10000:]))["roc_auc"]
        assert auc == pytest.approx(base_auc, abs=1e-9), f"{name} changed the ranking"
    # Isotonic is monotone but produces ties, which can only help or tie AUC.
    isotonic = calib_mod.get("isotonic").fit(distorted[:10000], y[:10000])
    iso_auc = m.evaluate(y[10000:], isotonic.transform(distorted[10000:]))["roc_auc"]
    assert iso_auc >= base_auc - 0.01


# --------------------------------------------------------------------------
# Threshold-based measures.
#
# These are reported because the rubric and the applied literature expect
# them, and because their dependence on an arbitrary threshold is itself a
# result. The tests below pin both the arithmetic and that dependence.
# --------------------------------------------------------------------------


def test_threshold_metrics_match_sklearn():
    """Every derived rate must agree with scikit-learn's own implementation."""
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                                 matthews_corrcoef, precision_score,
                                 recall_score)

    rng = np.random.default_rng(0)
    p = rng.random(2000)
    y = rng.binomial(1, p)
    predicted = (p >= 0.5).astype(int)

    got = m.threshold_metrics(y, p, 0.5)
    tn, fp, fn, tp = confusion_matrix(y, predicted).ravel()

    assert (got["tp"], got["fp"], got["tn"], got["fn"]) == (tp, fp, tn, fn)
    assert got["accuracy"] == pytest.approx(accuracy_score(y, predicted))
    assert got["sensitivity"] == pytest.approx(recall_score(y, predicted))
    assert got["precision"] == pytest.approx(precision_score(y, predicted))
    assert got["f1"] == pytest.approx(f1_score(y, predicted))
    assert got["mcc"] == pytest.approx(matthews_corrcoef(y, predicted))


def test_undefined_rates_are_nan_not_zero():
    """A rate with no denominator is unknown, which is not the same as zero.

    Reporting 0.0 for the precision of a model that flagged nobody would make
    it look worse than a model that flagged one patient and got it wrong.
    """
    y = np.array([0, 0, 0, 1])
    p = np.array([0.01, 0.02, 0.03, 0.04])
    got = m.threshold_metrics(y, p, 0.5)

    assert got["tp"] == 0 and got["fp"] == 0
    assert np.isnan(got["precision"])
    assert np.isnan(got["mcc"])
    assert got["sensitivity"] == 0.0     # the denominator exists: one positive
    assert got["accuracy"] == pytest.approx(0.75)


def test_accuracy_misleads_under_imbalance():
    """The claim the report makes about accuracy, pinned as a test.

    On a rare outcome at the default threshold, accuracy approaches the
    majority-class rate while sensitivity approaches zero. If this ever stops
    being true the corresponding passage in the report is wrong.
    """
    rng = np.random.default_rng(1)
    p = np.clip(rng.beta(2, 14, 20000), 1e-6, 1 - 1e-6)
    y = rng.binomial(1, p)

    at_default = m.threshold_metrics(y, p, 0.5)
    at_prevalence = m.threshold_metrics(y, p, float(y.mean()))

    assert at_default["accuracy"] > 0.85
    assert at_default["sensitivity"] < 0.05
    # Moving the threshold alone, with the model untouched, reverses it.
    assert at_prevalence["sensitivity"] > 10 * at_default["sensitivity"]
    assert at_prevalence["accuracy"] < at_default["accuracy"]


# --------------------------------------------------------------------------
# The expected-calibration-error floor.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1000, 5000])
def test_floor_is_correctly_calibrated(n):
    """Perfect models must exceed the floor's 95th percentile about 5% of the time.

    Testing a single perfect model against the 99th percentile would fail
    roughly once in a hundred seeds for no reason, so the check is on the
    exceedance rate over many replicates instead. That is also the property
    actually claimed: the floor is a reference distribution, and it is only
    useful if a model that is doing nothing wrong lands inside it at the
    stated rate.
    """
    rng = np.random.default_rng(2)
    true_p = np.clip(rng.beta(2, 14, n), 1e-6, 1 - 1e-6)

    floor = m.ece_null_distribution(true_p, n_sim=300, seed=3)
    assert np.median(floor) > 0, "a floor of exactly zero means the test is vacuous"

    cutoff = np.quantile(floor, 0.95)
    exceeded = sum(
        m.expected_calibration_error(rng.binomial(1, true_p), true_p) > cutoff
        for _ in range(150)
    )
    # Nominal is 7.5 of 150. Allow a wide band: this is a sanity check on the
    # reference distribution, not an exact test of its tail.
    assert exceeded <= 25, (
        f"{exceeded}/150 perfectly calibrated models exceeded the floor; "
        "the null distribution is too narrow"
    )


def test_floor_grows_as_folds_shrink():
    """Smaller folds must produce a larger floor, or the correction is useless."""
    rng = np.random.default_rng(4)
    big = np.clip(rng.beta(2, 14, 10000), 1e-6, 1 - 1e-6)
    small = big[:800]

    assert np.median(m.ece_null_distribution(small, n_sim=200, seed=5)) > \
        np.median(m.ece_null_distribution(big, n_sim=200, seed=5))


def test_genuinely_miscalibrated_model_exceeds_the_floor():
    """The floor must not excuse everything: real miscalibration still shows."""
    rng = np.random.default_rng(6)
    true_p = np.clip(rng.beta(2, 14, 5000), 1e-6, 1 - 1e-6)
    y = rng.binomial(1, true_p)

    # Halve the odds: a systematic, detectable distortion.
    odds = true_p / (1 - true_p)
    distorted = (odds / 2) / (1 + odds / 2)

    observed = m.expected_calibration_error(y, distorted)
    floor = m.ece_null_distribution(distorted, n_sim=200, seed=7)
    assert observed > np.quantile(floor, 0.95)
