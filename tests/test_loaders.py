"""Loader logic tests.

The CDC downloads cannot run in CI (and are blocked on some networks), but the
logic that runs *after* the download can and should be tested: merging
components on participant id, deriving the outcome from a lab value, applying
inclusion criteria, dropping leakage columns, and mapping survey sentinel codes
to missing.

These are the steps where a quiet mistake would corrupt every result -- for
example, treating an unmeasured HbA1c as a negative outcome, or leaving the
"don't know" code 9 in a variable as if it were a real value. Each is checked
against a small hand-built frame whose correct answer is obvious by inspection.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from calib.data import nhanes

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "datasets.yaml"


@pytest.fixture(scope="module")
def config():
    return yaml.safe_load(CONFIG_PATH.read_text())


def test_config_is_valid_yaml_with_both_datasets(config):
    assert "nhanes" in config and "brfss" in config
    for key in ("files", "target", "inclusion", "leakage_exclude", "categorical"):
        assert key in config["nhanes"], f"nhanes config missing {key}"
    for key in ("target", "vars", "categorical"):
        assert key in config["brfss"], f"brfss config missing {key}"


def test_every_nhanes_file_requests_seqn(config):
    """Components are merged on SEQN, so every one must request it."""
    for stem, spec in config["nhanes"]["files"].items():
        assert "SEQN" in spec["vars"], f"{stem} does not request SEQN"


def test_outcome_source_is_requested_and_excluded(config):
    """HbA1c must be downloaded, and must not survive as a predictor."""
    source = config["nhanes"]["target"]["source_var"]
    requested = {v for spec in config["nhanes"]["files"].values() for v in spec["vars"]}
    assert source in requested, f"{source} is never downloaded"
    assert source in config["nhanes"]["leakage_exclude"], f"{source} would leak"


def test_target_marks_unmeasured_as_missing_not_negative(config):
    """An unmeasured HbA1c must become NaN, never a negative outcome.

    This is the single most dangerous possible bug in the loader: treating
    participants without a lab result as healthy would inflate the apparent
    negative class and bias every model.
    """
    frame = pd.DataFrame({
        "SEQN": [1, 2, 3, 4],
        "LBXGH": [5.0, 6.5, 7.8, np.nan],   # below, at, above threshold, missing
        "RIDAGEYR": [40, 50, 60, 70],
    })
    _, target = nhanes._apply_target(frame, config["nhanes"])
    assert target.iloc[0] == False          # 5.0 < 6.5
    assert target.iloc[1] == True           # 6.5 >= 6.5, boundary is positive
    assert target.iloc[2] == True           # 7.8 >= 6.5
    assert pd.isna(target.iloc[3]), "missing HbA1c must stay missing, not become 0"


def test_inclusion_drops_minors_and_unmeasured(config):
    frame = pd.DataFrame({
        "SEQN": [1, 2, 3, 4, 5],
        "LBXGH": [5.0, 7.0, np.nan, 6.0, 8.0],
        "RIDAGEYR": [15, 45, 50, 19, 80],    # 15 and 19 are below the age cut
    })
    _, target = nhanes._apply_target(frame, config["nhanes"])
    kept = nhanes._apply_inclusion(frame, target, config["nhanes"])
    assert set(kept["SEQN"]) == {2, 5}, (
        "should keep only adults with a measured outcome"
    )


def test_inclusion_raises_rather_than_returning_nothing(config):
    """An empty analytic sample must fail loudly, not silently."""
    frame = pd.DataFrame({"SEQN": [1, 2], "LBXGH": [np.nan, np.nan],
                          "RIDAGEYR": [10, 12]})
    _, target = nhanes._apply_target(frame, config["nhanes"])
    with pytest.raises(Exception):
        nhanes._apply_inclusion(frame, target, config["nhanes"])


def test_blood_pressure_readings_are_averaged_and_sources_dropped():
    frame = pd.DataFrame({
        "SEQN": [1, 2],
        "BPXOSY1": [120.0, 130.0],
        "BPXOSY2": [122.0, np.nan],
        "BPXOSY3": [124.0, 140.0],
    })
    out = nhanes._derive(frame, ["systolic_mean"])
    assert out.loc[0, "systolic_mean"] == pytest.approx(122.0)
    assert out.loc[1, "systolic_mean"] == pytest.approx(135.0), (
        "the mean must skip missing readings, not propagate NaN"
    )
    for column in ("BPXOSY1", "BPXOSY2", "BPXOSY3"):
        assert column not in out.columns, "source readings should be replaced"


def test_derive_skips_features_whose_inputs_are_absent():
    """A missing optional component must not crash the loader."""
    frame = pd.DataFrame({"SEQN": [1, 2], "RIDAGEYR": [40, 50]})
    out = nhanes._derive(frame, ["systolic_mean", "not_a_real_feature"])
    assert "systolic_mean" not in out.columns
    assert len(out) == 2


def test_select_warns_but_continues_when_a_variable_is_renamed(caplog):
    """Variable names change between cycles; a rename must not be fatal."""
    frame = pd.DataFrame({"SEQN": [1, 2], "BMXBMI": [25.0, 30.0]})
    out = nhanes._select(frame, ["SEQN", "BMXBMI", "BMXWAIST"], "BMX")
    assert list(out.columns) == ["SEQN", "BMXBMI"]
    assert any("BMXWAIST" in record.message for record in caplog.records), (
        "a skipped variable should be logged so the user can fix the config"
    )


def test_select_fails_without_seqn():
    frame = pd.DataFrame({"BMXBMI": [25.0]})
    with pytest.raises(Exception):
        nhanes._select(frame, ["SEQN", "BMXBMI"], "BMX")


def test_brfss_drop_codes_exclude_ambiguous_diabetes_answers(config):
    """Gestational diabetes and prediabetes must not count as either class."""
    target = config["brfss"]["target"]
    assert target["positive_codes"] == [1]
    for code in (2, 4, 7, 9):
        assert code in target["drop_codes"], (
            f"BRFSS code {code} must be dropped, not silently treated as negative"
        )


def test_brfss_missing_codes_cover_the_categorical_variables(config):
    """Sentinel codes like 7 and 9 must be mapped out of every variable using them."""
    missing_codes = config["brfss"]["missing_codes"]
    for variable in ("GENHLTH", "SMOKE100", "CVDINFR4", "CHCKDNY2"):
        assert variable in missing_codes, f"{variable} has no sentinel mapping"
        assert 7 in missing_codes[variable] or 9 in missing_codes[variable]
    # The day-count variables use 77/99 rather than 7/9.
    for variable in ("MENTHLTH", "PHYSHLTH"):
        assert 77 in missing_codes[variable] and 99 in missing_codes[variable]


def test_dataset_summary_reports_correct_counts():
    from calib.data.synthetic import make_clinical_like

    dataset = make_clinical_like(500, seed=0)
    assert dataset.n_rows == 500
    assert dataset.n_features == dataset.X.shape[1]
    assert 0 < dataset.prevalence < 1
    assert f"{dataset.n_rows:,}" in dataset.summary()
    assert str(int(dataset.y.sum())) in dataset.summary().replace(",", "")
