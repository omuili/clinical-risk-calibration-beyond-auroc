"""Synthetic datasets that imitate the structure of the CDC files.

Purpose: let the whole pipeline be tested, and the metric code be validated,
without network access to cdc.gov. Two generators are provided.

``make_clinical_like`` mimics NHANES/BRFSS structurally -- mixed continuous and
categorical predictors, missing values, class imbalance, and a non-linear
outcome -- so a run exercises every code path. Because the generator knows each
record's true event probability, calibration metrics computed on it can be
checked against a known answer, which a real dataset never allows.

These data are for testing only. No result from them belongs in the report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .nhanes import Dataset


def make_clinical_like(
    n_rows: int = 4000,
    *,
    seed: int = 0,
    prevalence: float = 0.13,
    missing_rate: float = 0.05,
    return_true_prob: bool = False,
) -> Dataset | tuple[Dataset, np.ndarray]:
    """Build a synthetic dataset shaped like the clinical files.

    Parameters mirror the real data: roughly 13% prevalence matches adult
    diabetes in NHANES, and a few percent missingness matches the questionnaire
    components.
    """
    rng = np.random.default_rng(seed)

    age = np.clip(rng.normal(49, 18, n_rows), 20, 80)
    bmi = np.clip(rng.gamma(shape=30, scale=0.95, size=n_rows), 14, 70)
    systolic = np.clip(rng.normal(122, 17, n_rows) + 0.18 * (age - 49), 80, 220)
    diastolic = np.clip(rng.normal(72, 11, n_rows), 40, 130)
    cholesterol = np.clip(rng.normal(190, 40, n_rows), 80, 400)
    hdl = np.clip(rng.normal(53, 15, n_rows), 15, 120)
    triglycerides = np.clip(rng.lognormal(4.6, 0.55, n_rows), 20, 900)
    waist = np.clip(bmi * 2.6 + rng.normal(18, 8, n_rows), 55, 180)

    sex = rng.integers(1, 3, n_rows)
    race = rng.integers(1, 6, n_rows)
    education = rng.integers(1, 6, n_rows)
    smoker = rng.integers(1, 3, n_rows)
    hypertension = (systolic > 130).astype(int) + 1

    # Non-linear, interacting log-odds: tree ensembles should have something to
    # find that a linear model cannot represent exactly.
    z = (
        -3.2
        + 0.030 * (age - 49)
        + 0.085 * (bmi - 28)
        + 0.0009 * (bmi - 28) ** 2
        + 0.012 * (systolic - 122)
        + 0.0022 * (triglycerides - 150)
        - 0.020 * (hdl - 53)
        + 0.45 * (hypertension == 2)
        + 0.30 * (smoker == 1)
        + 0.0012 * np.maximum(waist - 100, 0) * np.maximum(bmi - 30, 0)
        + 0.25 * np.sin(age / 9.0)
    )
    # Shift the intercept so that observed prevalence matches the target.
    z += np.log(prevalence / (1 - prevalence)) - np.log(
        np.mean(1 / (1 + np.exp(-z))) / (1 - np.mean(1 / (1 + np.exp(-z))))
    )
    true_prob = 1.0 / (1.0 + np.exp(-z))
    y = rng.binomial(1, true_prob)

    frame = pd.DataFrame(
        {
            "age": age,
            "bmi": bmi,
            "waist": waist,
            "systolic_mean": systolic,
            "diastolic_mean": diastolic,
            "cholesterol": cholesterol,
            "hdl": hdl,
            "triglycerides": triglycerides,
            "sex": sex,
            "race": race,
            "education": education,
            "smoker": smoker,
            "hypertension": hypertension,
        }
    )

    if missing_rate > 0:
        for column in ("cholesterol", "hdl", "triglycerides", "waist", "education"):
            mask = rng.random(n_rows) < missing_rate
            frame.loc[mask, column] = np.nan

    dataset = Dataset(
        name=f"synthetic_n{n_rows}",
        X=frame,
        y=y.astype(int),
        categorical=["sex", "race", "education", "smoker", "hypertension"],
        description=(
            "Synthetic data imitating the structure of the CDC files. "
            "For pipeline testing and metric validation only."
        ),
    )
    if return_true_prob:
        return dataset, true_prob
    return dataset


def make_separable(n_rows: int = 2000, *, seed: int = 0) -> Dataset:
    """An easy, nearly separable dataset.

    Used in tests to confirm that AUROC approaches 1.0 and that a well
    specified model is close to calibrated, which catches sign errors and
    column misalignment in the metric code.
    """
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n_rows)
    x2 = rng.normal(0, 1, n_rows)
    z = 3.0 * x1 + 2.0 * x2
    y = rng.binomial(1, 1 / (1 + np.exp(-z)))
    return Dataset(
        name=f"separable_n{n_rows}",
        X=pd.DataFrame({"x1": x1, "x2": x2}),
        y=y.astype(int),
        categorical=[],
        description="Synthetic linearly separable data for metric validation.",
    )
