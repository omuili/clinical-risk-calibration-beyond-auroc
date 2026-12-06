"""Leakage-safe preprocessing.

Every transformation that learns from data -- imputation, scaling, one-hot
category discovery -- is wrapped in a scikit-learn ``Pipeline`` so that it is
fitted inside each cross-validation fold rather than once on the whole dataset.
Fitting a scaler or imputer on all rows before splitting is a common and easily
missed form of leakage: the test fold's distribution influences the training
representation. ``tests/test_leakage.py`` asserts that this does not happen.

The same preprocessing is applied to every model family so that differences in
measured performance come from the models and not from the pipeline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def split_columns(X: pd.DataFrame, categorical: list[str]) -> tuple[list[str], list[str]]:
    """Return (numeric, categorical) column names actually present in ``X``."""
    categorical = [c for c in categorical if c in X.columns]
    numeric = [c for c in X.columns if c not in categorical]
    return numeric, categorical


def build_preprocessor(X: pd.DataFrame, categorical: list[str],
                       *, scale: bool = True) -> ColumnTransformer:
    """Build the column transformer used by every model.

    Numeric columns are median-imputed and optionally standardized. Categorical
    columns are mode-imputed and one-hot encoded, with unseen categories
    ignored at transform time so that a category appearing only in a test fold
    cannot raise.
    """
    numeric, cats = split_columns(X, categorical)

    numeric_steps: list[tuple[str, object]] = [
        ("impute", SimpleImputer(strategy="median")),
    ]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))

    transformers = []
    if numeric:
        transformers.append(("num", Pipeline(numeric_steps), numeric))
    if cats:
        transformers.append((
            "cat",
            Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore",
                                         sparse_output=False,
                                         min_frequency=10)),
            ]),
            cats,
        ))

    if not transformers:
        raise ValueError("No columns to preprocess.")

    return ColumnTransformer(
        transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_pipeline(estimator, X: pd.DataFrame, categorical: list[str],
                  *, scale: bool = True) -> Pipeline:
    """Wrap ``estimator`` behind the shared preprocessor."""
    return Pipeline([
        ("prep", build_preprocessor(X, categorical, scale=scale)),
        ("model", estimator),
    ])


def describe(X: pd.DataFrame, y: np.ndarray, categorical: list[str]) -> pd.DataFrame:
    """Per-column summary for the data-preparation report.

    Reporting missingness and class balance per variable is required by the
    TRIPOD+AI checklist, and it is also how data problems get noticed early.
    """
    numeric, cats = split_columns(X, categorical)
    rows = []
    for column in X.columns:
        series = X[column]
        kind = "categorical" if column in cats else "numeric"
        row = {
            "variable": column,
            "type": kind,
            "missing_n": int(series.isna().sum()),
            "missing_pct": round(100 * series.isna().mean(), 2),
        }
        if kind == "numeric":
            values = pd.to_numeric(series, errors="coerce")
            row.update({
                "mean": round(float(values.mean()), 3) if values.notna().any() else np.nan,
                "sd": round(float(values.std()), 3) if values.notna().any() else np.nan,
                "min": round(float(values.min()), 3) if values.notna().any() else np.nan,
                "max": round(float(values.max()), 3) if values.notna().any() else np.nan,
                "n_levels": np.nan,
            })
        else:
            row.update({"mean": np.nan, "sd": np.nan, "min": np.nan, "max": np.nan,
                        "n_levels": int(series.nunique(dropna=True))})
        rows.append(row)
    return pd.DataFrame(rows)
