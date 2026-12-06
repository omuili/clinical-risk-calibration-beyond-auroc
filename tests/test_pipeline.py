"""End-to-end and analysis tests.

Checks that a complete run produces the expected shape of output, that the
Holm correction is right, and that paired comparisons line up on the correct
folds. A mistake in the pairing would silently compare unrelated estimates.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from calib import analysis
from calib import models as models_mod
from calib.data import synthetic
from calib.experiment import Protocol, collect_test_predictions, run_dataset


@pytest.fixture(scope="module")
def small_run():
    dataset = synthetic.make_clinical_like(900, seed=3)
    protocol = Protocol(n_splits=3, n_seeds=2, base_seed=42,
                        tuning_enabled=True, tuning_n_iter=3,
                        tuning_inner_splits=2, calibration_frac=0.25)
    models = ["logistic_regression", "decision_tree"]
    calibrators = ["raw", "platt", "isotonic", "beta"]
    metrics, tuning = run_dataset(dataset, protocol, models, calibrators,
                                  progress=False)
    return dataset, protocol, models, calibrators, metrics, tuning


def test_run_produces_one_row_per_configuration_and_fold(small_run):
    _, protocol, models, calibrators, metrics, _ = small_run
    expected = protocol.n_splits * protocol.n_seeds * len(models) * len(calibrators)
    assert len(metrics) == expected, f"expected {expected} rows, got {len(metrics)}"
    assert set(metrics["model"]) == set(models)
    assert set(metrics["calibrator"]) == set(calibrators)
    assert metrics["fold"].nunique() == protocol.n_splits
    assert metrics["seed"].nunique() == protocol.n_seeds


def test_every_metric_is_populated(small_run):
    *_, metrics, _ = small_run
    for column in ("roc_auc", "pr_auc", "ece", "brier", "log_loss",
                   "calibration_slope", "calibration_intercept"):
        assert column in metrics.columns, f"{column} missing"
        assert metrics[column].notna().all(), f"{column} has missing values"
    assert (metrics["roc_auc"].between(0, 1)).all()
    assert (metrics["ece"] >= 0).all()


def test_tuning_records_one_row_per_fit(small_run):
    _, protocol, models, _, _, tuning = small_run
    expected = protocol.n_splits * protocol.n_seeds * len(models)
    assert len(tuning) == expected


def test_raw_and_calibrated_share_the_same_base_model(small_run):
    """All calibrators must be applied to one fit, so AUC is identical.

    Platt and beta are strictly monotone, so they cannot change the ranking.
    If AUC differs between raw and Platt for the same fold, the base model was
    refitted and the comparison is no longer paired.
    """
    *_, metrics, _ = small_run
    for keys, chunk in metrics.groupby(["model", "seed", "fold"]):
        raw = chunk[chunk["calibrator"] == "raw"]["roc_auc"].iloc[0]
        platt = chunk[chunk["calibrator"] == "platt"]["roc_auc"].iloc[0]
        assert platt == pytest.approx(raw, abs=1e-9), (
            f"{keys}: AUC changed under Platt scaling, so the base model differs"
        )


def test_predictions_cover_every_row_once_per_configuration(small_run):
    dataset, protocol, models, calibrators, _, _ = small_run
    predictions = collect_test_predictions(dataset, protocol, models,
                                           calibrators, seed_index=0)
    per_config = len(predictions) / (len(models) * len(calibrators))
    assert per_config == pytest.approx(dataset.n_rows), (
        "each configuration should predict every row exactly once across folds"
    )
    assert predictions["y_prob"].between(0, 1).all()


def test_holm_correction_matches_a_worked_example():
    p_values = [0.01, 0.02, 0.03, 0.04]
    adjusted, reject = analysis.holm(p_values, alpha=0.05)
    # Ranked: 0.01*4 = 0.04, 0.02*3 = 0.06, 0.03*2 = 0.06, 0.04*1 = 0.06,
    # then made monotone non-decreasing.
    np.testing.assert_allclose(adjusted, [0.04, 0.06, 0.06, 0.06], atol=1e-12)
    assert list(reject) == [True, False, False, False]


def test_holm_is_never_less_conservative_than_the_raw_p_value():
    rng = np.random.default_rng(0)
    p_values = rng.uniform(0, 1, 40).tolist()
    adjusted, _ = analysis.holm(p_values)
    assert np.all(np.asarray(adjusted) >= np.asarray(p_values) - 1e-12)
    assert np.all(np.asarray(adjusted) <= 1.0 + 1e-12)


def test_holm_handles_missing_p_values():
    adjusted, reject = analysis.holm([0.01, float("nan"), 0.5])
    assert np.isnan(adjusted[1])
    assert not reject[1]


def test_paired_comparison_uses_matched_folds():
    """A comparison must pair on (seed, fold), not compare pooled means."""
    frame = pd.DataFrame({
        "dataset": ["d"] * 8,
        "model": ["a"] * 4 + ["b"] * 4,
        "calibrator": ["raw"] * 8,
        "seed": [1, 1, 2, 2] * 2,
        "fold": [0, 1, 0, 1] * 2,
        "roc_auc": [0.70, 0.80, 0.60, 0.90,   # model a
                    0.72, 0.82, 0.62, 0.92],  # model b: +0.02 every fold
    })
    result = analysis.compare(frame, "roc_auc",
                              {"model": "b"}, {"model": "a"}, label="b vs a")
    assert result["n_pairs"] == 4
    assert result["mean_diff"] == pytest.approx(0.02)
    # Every fold moves the same way, so the interval must exclude zero.
    assert result["ci_lo"] > 0
    assert result["better"] == "left"


def test_comparison_direction_respects_lower_is_better():
    frame = pd.DataFrame({
        "dataset": ["d"] * 6, "model": ["a"] * 3 + ["b"] * 3,
        "calibrator": ["raw"] * 6, "seed": [1, 1, 1] * 2, "fold": [0, 1, 2] * 2,
        "ece": [0.01, 0.02, 0.03, 0.05, 0.06, 0.07],
    })
    result = analysis.compare(frame, "ece", {"model": "a"}, {"model": "b"},
                              label="a vs b")
    assert result["mean_diff"] < 0
    assert result["better"] == "left", "lower ECE should be reported as better"


def test_comparison_direction_respects_ideal_value():
    """Calibration slope is best at 1.0, not at its maximum."""
    frame = pd.DataFrame({
        "dataset": ["d"] * 6, "model": ["a"] * 3 + ["b"] * 3,
        "calibrator": ["raw"] * 6, "seed": [1, 1, 1] * 2, "fold": [0, 1, 2] * 2,
        "calibration_slope": [1.02, 0.98, 1.00, 1.60, 1.70, 1.50],
    })
    result = analysis.compare(frame, "calibration_slope",
                              {"model": "a"}, {"model": "b"}, label="a vs b")
    assert result["better"] == "left", "slope nearer 1.0 should be reported as better"


def test_analysis_runs_on_a_real_result_frame(small_run):
    *_, metrics, _ = small_run
    tables = analysis.run_all(metrics)
    for name in ("summary", "rq1_discrimination", "rq2_raw_calibration",
                 "rq3_calibration_vs_raw", "rq4_best"):
        assert name in tables, f"{name} missing from the analysis output"
        assert not tables[name].empty, f"{name} is empty"
    summary = tables["summary"]
    assert {"roc_auc_mean", "roc_auc_lo", "roc_auc_hi", "ece_mean"} <= set(summary.columns)
    # The interval must bracket the mean.
    assert (summary["roc_auc_lo"] <= summary["roc_auc_mean"]).all()
    assert (summary["roc_auc_mean"] <= summary["roc_auc_hi"]).all()


def test_model_registry_is_consistent():
    for name in models_mod.available():
        spec = models_mod.get(name)
        assert spec.name == name
        assert spec.label
        assert spec.role, f"{name} has no documented role"
        estimator = spec.build(0)
        assert hasattr(estimator, "predict_proba"), f"{name} cannot output probabilities"
        for key in spec.search_space:
            assert key.startswith("model__"), (
                f"{name}: search space key {key!r} must be prefixed with 'model__' "
                "to address the estimator inside the pipeline"
            )
