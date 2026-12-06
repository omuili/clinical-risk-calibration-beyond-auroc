"""Post-hoc calibration maps.

Four treatments are compared:

``raw``       the model's own probabilities, uncorrected.
``platt``     Platt scaling: a logistic map fitted to the scores. One parameter
              pair, so it is stable on small calibration sets but can only undo
              a sigmoid-shaped distortion.
``isotonic``  isotonic regression: any monotone map. Flexible, but it is
              non-parametric and known to overfit small calibration sets.
``beta``      beta calibration: a logistic map on ``[log p, -log(1-p)]``,
              which spans a richer parametric family than Platt while still
              using few parameters.

Every calibrator is fitted on a validation split carved out of the training
fold and never on test data. All four share one interface so that the
experiment runner treats them interchangeably.

Beta calibration is implemented here in a few lines rather than taken from a
package, so the project has one fewer dependency and the method is auditable.
It follows the three-parameter "abm" form of Kull, Silva Filho and Flach
(2017), fitted by logistic regression on the two log-transformed features.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

_EPS = 1e-12


class Calibrator(Protocol):
    """Maps uncalibrated probabilities to calibrated ones."""

    def fit(self, p: np.ndarray, y: np.ndarray) -> "Calibrator": ...
    def transform(self, p: np.ndarray) -> np.ndarray: ...


def _clip(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float).ravel(), _EPS, 1 - _EPS)


class RawCalibrator:
    """Identity map: the uncorrected baseline."""

    name = "raw"

    def fit(self, p: np.ndarray, y: np.ndarray) -> "RawCalibrator":
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        return _clip(p)


class PlattCalibrator:
    """Logistic regression on the logit of the predicted probability."""

    name = "platt"

    def __init__(self) -> None:
        self._model: LogisticRegression | None = None
        self._constant: float | None = None

    def fit(self, p: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        p = _clip(p)
        y = np.asarray(y).ravel()
        if len(np.unique(y)) < 2:
            # Degenerate calibration split: fall back to the observed rate.
            self._constant = float(np.mean(y)) if len(y) else 0.5
            return self
        logits = np.log(p / (1 - p)).reshape(-1, 1)
        self._model = LogisticRegression(C=1e10, solver="lbfgs", max_iter=5000)
        self._model.fit(logits, y)
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        p = _clip(p)
        if self._model is None:
            return np.full_like(p, self._constant if self._constant is not None else 0.5)
        logits = np.log(p / (1 - p)).reshape(-1, 1)
        return _clip(self._model.predict_proba(logits)[:, 1])


class IsotonicCalibrator:
    """Monotone step map fitted by isotonic regression."""

    name = "isotonic"

    def __init__(self) -> None:
        self._model: IsotonicRegression | None = None
        self._constant: float | None = None

    def fit(self, p: np.ndarray, y: np.ndarray) -> "IsotonicCalibrator":
        p = _clip(p)
        y = np.asarray(y).ravel().astype(float)
        if len(np.unique(y)) < 2:
            self._constant = float(np.mean(y)) if len(y) else 0.5
            return self
        self._model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self._model.fit(p, y)
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        p = _clip(p)
        if self._model is None:
            return np.full_like(p, self._constant if self._constant is not None else 0.5)
        return _clip(self._model.predict(p))


class BetaCalibrator:
    """Beta calibration: logistic regression on [log p, -log(1 - p)].

    The two features let the fitted map take shapes Platt scaling cannot,
    including the inverse-sigmoid pattern that appears when a model is
    under-confident, while using only three parameters in total.
    """

    name = "beta"

    def __init__(self) -> None:
        self._model: LogisticRegression | None = None
        self._constant: float | None = None

    @staticmethod
    def _features(p: np.ndarray) -> np.ndarray:
        p = _clip(p)
        return np.column_stack([np.log(p), -np.log(1 - p)])

    def fit(self, p: np.ndarray, y: np.ndarray) -> "BetaCalibrator":
        y = np.asarray(y).ravel()
        if len(np.unique(y)) < 2:
            self._constant = float(np.mean(y)) if len(y) else 0.5
            return self
        self._model = LogisticRegression(C=1e10, solver="lbfgs", max_iter=5000)
        self._model.fit(self._features(p), y)
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        p = _clip(p)
        if self._model is None:
            return np.full_like(p, self._constant if self._constant is not None else 0.5)
        return _clip(self._model.predict_proba(self._features(p))[:, 1])


REGISTRY: dict[str, type] = {
    "raw": RawCalibrator,
    "platt": PlattCalibrator,
    "isotonic": IsotonicCalibrator,
    "beta": BetaCalibrator,
}

LABELS: dict[str, str] = {
    "raw": "Uncalibrated",
    "platt": "Platt scaling",
    "isotonic": "Isotonic regression",
    "beta": "Beta calibration",
}


def get(name: str) -> Calibrator:
    if name not in REGISTRY:
        raise ValueError(f"unknown calibrator {name!r}; choose from {sorted(REGISTRY)}")
    return REGISTRY[name]()


def available() -> list[str]:
    return list(REGISTRY)
