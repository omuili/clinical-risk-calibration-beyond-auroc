"""The five model families and their hyperparameter search spaces.

Implementations are deliberately standard: the contribution of this study is
the evaluation protocol, not a new architecture, and well-known implementations
keep the results reproducible by anyone.

Search spaces are tuned on log loss rather than AUC. Log loss is a proper
scoring rule, so it rewards calibrated probabilities as well as correct
ranking; selecting on AUC can prefer a model that ranks well but is badly
calibrated, which would confound the question this study asks. A sensitivity
analysis that tunes on AUC instead is available with --tuning-metric roc_auc.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:  # pragma: no cover
    HAS_XGBOOST = False


@dataclass
class ModelSpec:
    """A model family: how to build it, what to search, and whether to scale."""

    name: str
    label: str
    short: str
    factory: Callable[[int], Any]
    search_space: dict[str, Any] = field(default_factory=dict)
    needs_scaling: bool = True
    role: str = ""

    def build(self, seed: int):
        return self.factory(seed)


def _logistic(seed: int) -> LogisticRegression:
    return LogisticRegression(max_iter=5000, solver="lbfgs", random_state=seed)


def _tree(seed: int) -> DecisionTreeClassifier:
    return DecisionTreeClassifier(random_state=seed)


def _forest(seed: int) -> RandomForestClassifier:
    # n_jobs=1 deliberately: the hyperparameter search parallelizes over
    # candidates, and letting the estimator also fan out oversubscribes the
    # CPU and runs slower than either level of parallelism alone.
    return RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1)


def _mlp(seed: int) -> MLPClassifier:
    return MLPClassifier(max_iter=1200, early_stopping=True,
                         n_iter_no_change=15, random_state=seed)


def _xgboost(seed: int):
    if not HAS_XGBOOST:
        raise ImportError(
            "xgboost is required for the gradient_boosting model. "
            "Install it with: pip install xgboost"
        )
    return XGBClassifier(
        n_estimators=400,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=seed,
        n_jobs=1,          # see the note on _forest
        verbosity=0,
    )


REGISTRY: dict[str, ModelSpec] = {
    "logistic_regression": ModelSpec(
        name="logistic_regression",
        label="Logistic regression",
        short="Logistic",
        factory=_logistic,
        search_space={"model__C": loguniform(1e-3, 1e2)},
        needs_scaling=True,
        role="Clinical reference model; usually well calibrated by construction.",
    ),
    "decision_tree": ModelSpec(
        name="decision_tree",
        label="Decision tree",
        short="Tree",
        factory=_tree,
        search_space={
            "model__max_depth": randint(2, 20),
            "model__min_samples_leaf": randint(5, 200),
            "model__min_samples_split": randint(2, 50),
            "model__ccp_alpha": loguniform(1e-5, 1e-2),
        },
        needs_scaling=False,
        role="Base of the tree family; expected to be the weakest.",
    ),
    "random_forest": ModelSpec(
        name="random_forest",
        label="Random forest",
        short="Forest",
        factory=_forest,
        search_space={
            "model__max_depth": randint(3, 30),
            "model__min_samples_leaf": randint(1, 50),
            "model__max_features": uniform(0.1, 0.9),
        },
        needs_scaling=False,
        role="Bagged trees; reported relatively well calibrated in recent work.",
    ),
    "gradient_boosting": ModelSpec(
        name="gradient_boosting",
        label="Gradient boosting (XGBoost)",
        short="XGBoost",
        factory=_xgboost,
        search_space={
            "model__max_depth": randint(2, 10),
            "model__learning_rate": loguniform(0.01, 0.3),
            "model__subsample": uniform(0.6, 0.4),
            "model__colsample_bytree": uniform(0.5, 0.5),
            "model__min_child_weight": randint(1, 20),
            "model__reg_lambda": loguniform(1e-2, 1e2),
        },
        needs_scaling=False,
        role="Strongest tabular baseline; raw probabilities often distorted.",
    ),
    "mlp": ModelSpec(
        name="mlp",
        label="Multilayer perceptron",
        short="MLP",
        factory=_mlp,
        search_space={
            "model__hidden_layer_sizes": [(32,), (64,), (128,), (64, 32), (128, 64)],
            "model__alpha": loguniform(1e-5, 1e-1),
            "model__learning_rate_init": loguniform(1e-4, 1e-2),
        },
        needs_scaling=True,
        role="Deep learning representative at this sample size.",
    ),
}


def get(name: str) -> ModelSpec:
    if name not in REGISTRY:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(REGISTRY)}")
    return REGISTRY[name]


def available() -> list[str]:
    """Model names that can actually be built in this environment."""
    names = []
    for name, spec in REGISTRY.items():
        if name == "gradient_boosting" and not HAS_XGBOOST:
            continue
        names.append(name)
    return names
