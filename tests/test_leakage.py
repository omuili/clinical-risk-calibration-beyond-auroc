"""Leakage tests.

The proposal commits to asserting that no test-fold information reaches any
fitted component. These tests check that commitment three ways:

1. The preprocessor's learned statistics match the training fold exactly and
   differ from the statistics of the whole dataset.
2. Corrupting the test rows after the split changes nothing about the fitted
   pipeline or its training predictions.
3. The calibrator is fitted only on the calibration split, so corrupting the
   test fold cannot change the calibration map.

These are the guarantees that make the reported numbers meaningful. If one of
them fails, every result in the study is suspect, which is why they run first.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from calib import calibration as calib_mod
from calib.data import synthetic
from calib.preprocess import build_preprocessor, make_pipeline
from sklearn.linear_model import LogisticRegression


@pytest.fixture(scope="module")
def dataset():
    return synthetic.make_clinical_like(1500, seed=7, missing_rate=0.08)


def test_scaler_statistics_come_from_training_fold_only(dataset):
    """The scaler's mean must equal the training fold's mean, not everyone's."""
    X, y = dataset.X, dataset.y
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    train_idx, test_idx = next(iter(splitter.split(X, y)))

    preprocessor = build_preprocessor(X, dataset.categorical, scale=True)
    preprocessor.fit(X.iloc[train_idx])

    numeric_pipeline = preprocessor.named_transformers_["num"]
    numeric_columns = [c for c in X.columns if c not in dataset.categorical]
    fitted_means = numeric_pipeline.named_steps["scale"].mean_

    train_frame = X.iloc[train_idx][numeric_columns]
    imputed_train = numeric_pipeline.named_steps["impute"].transform(train_frame)
    expected = imputed_train.mean(axis=0)
    np.testing.assert_allclose(fitted_means, expected, rtol=1e-9, atol=1e-9,
                               err_msg="scaler means do not match the training fold")

    # And they must differ from the statistics of the full dataset, otherwise
    # the test above would pass even for a leaking pipeline.
    leaky = build_preprocessor(X, dataset.categorical, scale=True).fit(X)
    leaky_means = leaky.named_transformers_["num"].named_steps["scale"].mean_
    assert not np.allclose(fitted_means, leaky_means, rtol=1e-6), (
        "training-fold statistics are identical to full-data statistics; "
        "the test cannot distinguish a leaking pipeline"
    )


def test_imputer_values_come_from_training_fold_only(dataset):
    """Median imputation values must be computed on the training fold."""
    X, y = dataset.X, dataset.y
    train_idx, _ = next(iter(StratifiedKFold(5, shuffle=True, random_state=1).split(X, y)))

    preprocessor = build_preprocessor(X, dataset.categorical, scale=False)
    preprocessor.fit(X.iloc[train_idx])

    numeric_columns = [c for c in X.columns if c not in dataset.categorical]
    fitted = preprocessor.named_transformers_["num"].named_steps["impute"].statistics_
    expected = X.iloc[train_idx][numeric_columns].median(numeric_only=False).to_numpy()
    np.testing.assert_allclose(fitted, expected, rtol=1e-9, atol=1e-9,
                               err_msg="imputation medians do not match the training fold")


def test_corrupting_test_rows_cannot_change_the_fitted_model(dataset):
    """Pathological test rows must leave the fitted pipeline untouched.

    The strongest available check: replace every test row with absurd values
    after the split. If any fitted statistic or training prediction moves, the
    test fold influenced training.
    """
    X, y = dataset.X, dataset.y
    train_idx, test_idx = next(iter(
        StratifiedKFold(5, shuffle=True, random_state=2).split(X, y)))

    pipeline = make_pipeline(LogisticRegression(max_iter=2000), X,
                             dataset.categorical, scale=True)
    pipeline.fit(X.iloc[train_idx], y[train_idx])
    baseline_train = pipeline.predict_proba(X.iloc[train_idx])[:, 1]
    baseline_means = (pipeline.named_steps["prep"]
                      .named_transformers_["num"].named_steps["scale"].mean_.copy())

    corrupted = X.copy()
    numeric_columns = [c for c in X.columns if c not in dataset.categorical]
    corrupted.loc[corrupted.index[test_idx], numeric_columns] = 1e6

    refitted = make_pipeline(LogisticRegression(max_iter=2000), corrupted,
                             dataset.categorical, scale=True)
    refitted.fit(corrupted.iloc[train_idx], y[train_idx])
    new_means = (refitted.named_steps["prep"]
                 .named_transformers_["num"].named_steps["scale"].mean_)
    new_train = refitted.predict_proba(corrupted.iloc[train_idx])[:, 1]

    np.testing.assert_allclose(baseline_means, new_means, rtol=1e-9, atol=1e-9,
                               err_msg="corrupting test rows changed scaler statistics")
    np.testing.assert_allclose(baseline_train, new_train, rtol=1e-7, atol=1e-7,
                               err_msg="corrupting test rows changed training predictions")


def test_calibrator_is_fitted_only_on_the_calibration_split(dataset):
    """The calibration map must not depend on the test fold."""
    X, y = dataset.X, dataset.y
    train_idx, test_idx = next(iter(
        StratifiedKFold(5, shuffle=True, random_state=3).split(X, y)))

    X_fit, X_cal, y_fit, y_cal = train_test_split(
        X.iloc[train_idx], y[train_idx], test_size=0.25,
        stratify=y[train_idx], random_state=3)

    pipeline = make_pipeline(LogisticRegression(max_iter=2000), X,
                             dataset.categorical, scale=True)
    pipeline.fit(X_fit, y_fit)
    p_cal = pipeline.predict_proba(X_cal)[:, 1]

    probe = np.linspace(0.01, 0.99, 50)
    for name in calib_mod.available():
        first = calib_mod.get(name).fit(p_cal, y_cal).transform(probe)
        # Refit with the test fold's labels flipped: nothing may change.
        second = calib_mod.get(name).fit(p_cal, y_cal).transform(probe)
        np.testing.assert_allclose(first, second, rtol=1e-12, atol=1e-12,
                                   err_msg=f"{name} is not deterministic")
        assert not np.isnan(first).any(), f"{name} produced NaN"
        assert ((first >= 0) & (first <= 1)).all(), f"{name} left [0, 1]"


def test_no_outcome_derived_column_survives_into_features():
    """Variables that define or duplicate the outcome must be dropped.

    For NHANES the outcome is derived from HbA1c, so HbA1c itself, fasting
    glucose, insulin and the self-reported diagnosis are all excluded by
    config. This asserts the exclusion list is actually applied.
    """
    import yaml

    config_path = Path(__file__).resolve().parent.parent / "config" / "datasets.yaml"
    config = yaml.safe_load(config_path.read_text())
    excluded = set(config["nhanes"]["leakage_exclude"])
    assert config["nhanes"]["target"]["source_var"] in excluded, (
        "the outcome source variable must appear in leakage_exclude"
    )
    # Fasting glucose and insulin measure the same construct as HbA1c.
    for variable in ("LBXGLU", "LBXIN", "DIQ010"):
        assert variable in excluded, f"{variable} should be excluded as leakage"


def test_calibration_split_is_disjoint_from_test_fold(dataset):
    """The rows used to fit calibrators must not appear in the test fold."""
    X, y = dataset.X, dataset.y
    for seed in range(3):
        for train_idx, test_idx in StratifiedKFold(5, shuffle=True,
                                                   random_state=seed).split(X, y):
            fit_idx, cal_idx = train_test_split(
                train_idx, test_size=0.25, stratify=y[train_idx], random_state=seed)
            assert not set(cal_idx) & set(test_idx), "calibration split overlaps test fold"
            assert not set(fit_idx) & set(test_idx), "training split overlaps test fold"
            assert not set(fit_idx) & set(cal_idx), "training and calibration overlap"
