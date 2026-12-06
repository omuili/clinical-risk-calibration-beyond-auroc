"""The cross-validation experiment.

Protocol, per dataset:

  for each seed:
    stratified K-fold split of the whole dataset
    for each outer fold:
      the training part is split again into a tuning part and a calibration part
      for each model family:
        hyperparameters are selected by randomized search on the tuning part
        the tuned pipeline is refitted on the tuning part
        predictions are made for the calibration part and the test fold
        for each calibrator:
          the calibrator is fitted on the calibration-part predictions
          it is applied to the test-fold predictions
          every metric is recorded

Two properties of this design matter for the research question.

First, all model families see identical folds, identical preprocessing and
identical calibration splits, so differences between them cannot come from the
protocol. Recent benchmark work found that the validation method alone shifts
measured performance substantially, which is why it is held fixed here.

Second, the base model is fitted once per fold and all four calibrators are
applied to the same predictions. The comparison between calibrators is
therefore exactly paired: any difference is attributable to the calibration map
and not to a different fit of the underlying model.

No test fold influences preprocessing, hyperparameter selection or calibrator
fitting at any point.
"""

from __future__ import annotations

import logging
import time
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)

from . import calibration as calib_mod
from . import metrics as metrics_mod
from . import models as models_mod
from .data import Dataset
from .preprocess import make_pipeline

LOGGER = logging.getLogger(__name__)


@dataclass
class Protocol:
    """Experiment settings, normally loaded from config/experiment.yaml."""

    n_splits: int = 5
    n_seeds: int = 10
    base_seed: int = 20261102
    tuning_enabled: bool = True
    tuning_n_iter: int = 30
    tuning_inner_splits: int = 3
    tuning_scoring: str = "neg_log_loss"
    calibration_frac: float = 0.25
    max_rows: int | None = None
    ece_bins: int = 10
    ece_strategy: str = "quantile"
    net_benefit_thresholds: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)

    @classmethod
    def from_config(cls, config: dict, profile: str = "full") -> "Protocol":
        if profile not in config.get("profiles", {}):
            raise ValueError(
                f"profile {profile!r} not in config; "
                f"available: {sorted(config.get('profiles', {}))}"
            )
        p = config["profiles"][profile]
        tuning = p.get("tuning", {})
        metrics_cfg = config.get("metrics", {})
        return cls(
            n_splits=p["n_splits"],
            n_seeds=p["n_seeds"],
            base_seed=p.get("base_seed", 20261102),
            tuning_enabled=tuning.get("enabled", True),
            tuning_n_iter=tuning.get("n_iter", 30),
            tuning_inner_splits=tuning.get("inner_splits", 3),
            tuning_scoring=tuning.get("scoring", "neg_log_loss"),
            calibration_frac=p.get("calibration_frac", 0.25),
            max_rows=p.get("max_rows"),
            ece_bins=metrics_cfg.get("ece_bins", 10),
            ece_strategy=metrics_cfg.get("ece_strategy", "quantile"),
            net_benefit_thresholds=tuple(
                metrics_cfg.get("net_benefit_thresholds",
                                [0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
            ),
        )

    @property
    def n_fits(self) -> int:
        return self.n_splits * self.n_seeds


def _cap_rows(dataset: Dataset, max_rows: int | None, seed: int) -> Dataset:
    """Stratified cap on dataset size, for the quick profile."""
    if not max_rows or dataset.n_rows <= max_rows:
        return dataset
    rng = np.random.default_rng(seed)
    keep: list[np.ndarray] = []
    for label in (0, 1):
        pool = np.flatnonzero(dataset.y == label)
        share = min(len(pool), max(1, round(max_rows * len(pool) / dataset.n_rows)))
        keep.append(rng.choice(pool, size=share, replace=False))
    index = np.sort(np.concatenate(keep))
    LOGGER.info("capped %s to %d rows", dataset.name, len(index))
    return Dataset(
        name=dataset.name,
        X=dataset.X.iloc[index].reset_index(drop=True),
        y=dataset.y[index],
        categorical=dataset.categorical,
        description=dataset.description + f" Capped to {len(index)} rows for speed.",
    )


def _tune(spec: models_mod.ModelSpec, X, y, categorical, protocol: Protocol, seed: int):
    """Select hyperparameters by randomized search inside the training data."""
    pipeline = make_pipeline(spec.build(seed), X, categorical, scale=spec.needs_scaling)
    if not protocol.tuning_enabled or not spec.search_space:
        pipeline.fit(X, y)
        return pipeline, {}

    inner = StratifiedKFold(
        n_splits=protocol.tuning_inner_splits, shuffle=True, random_state=seed
    )
    search = RandomizedSearchCV(
        pipeline,
        param_distributions=spec.search_space,
        n_iter=protocol.tuning_n_iter,
        scoring=protocol.tuning_scoring,
        cv=inner,
        random_state=seed,
        n_jobs=-1,
        refit=True,
        error_score="raise",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        search.fit(X, y)
    return search.best_estimator_, dict(search.best_params_)


def run_dataset(dataset: Dataset, protocol: Protocol,
                model_names: list[str], calibrator_names: list[str],
                *, progress: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full protocol on one dataset.

    Returns (per-fold metrics, chosen hyperparameters).
    """
    dataset = _cap_rows(dataset, protocol.max_rows, protocol.base_seed)
    X, y, categorical = dataset.X, dataset.y, dataset.categorical

    records: list[dict] = []
    tuning_records: list[dict] = []
    total = protocol.n_seeds * protocol.n_splits * len(model_names)
    done = 0
    started = time.time()

    for seed_index in range(protocol.n_seeds):
        seed = protocol.base_seed + seed_index
        splitter = StratifiedKFold(n_splits=protocol.n_splits, shuffle=True,
                                   random_state=seed)

        for fold, (train_idx, test_idx) in enumerate(splitter.split(X, y)):
            X_train_all = X.iloc[train_idx]
            y_train_all = y[train_idx]
            X_test = X.iloc[test_idx]
            y_test = y[test_idx]

            # Hold out part of the training fold to fit the calibrators. This
            # split is identical for every model family in this fold.
            X_fit, X_cal, y_fit, y_cal = train_test_split(
                X_train_all, y_train_all,
                test_size=protocol.calibration_frac,
                stratify=y_train_all,
                random_state=seed,
            )

            for model_name in model_names:
                spec = models_mod.get(model_name)
                try:
                    fitted, best_params = _tune(
                        spec, X_fit, y_fit, categorical, protocol, seed
                    )
                    p_cal = fitted.predict_proba(X_cal)[:, 1]
                    p_test = fitted.predict_proba(X_test)[:, 1]
                except Exception as exc:  # pragma: no cover - defensive
                    LOGGER.error("%s failed on seed %d fold %d: %s",
                                 model_name, seed, fold, exc)
                    done += 1
                    continue

                tuning_records.append({
                    "dataset": dataset.name, "model": model_name,
                    "seed": seed, "fold": fold,
                    **{k.replace("model__", ""): v for k, v in best_params.items()},
                })

                for calibrator_name in calibrator_names:
                    calibrator = calib_mod.get(calibrator_name)
                    calibrator.fit(p_cal, y_cal)
                    p_final = calibrator.transform(p_test)

                    scores = metrics_mod.evaluate(
                        y_test, p_final,
                        n_bins=protocol.ece_bins,
                        strategy=protocol.ece_strategy,
                        thresholds=list(protocol.net_benefit_thresholds),
                    )
                    records.append({
                        "dataset": dataset.name,
                        "model": model_name,
                        "calibrator": calibrator_name,
                        "seed": seed,
                        "fold": fold,
                        **scores,
                    })

                done += 1
                if progress and (done % max(1, total // 20) == 0 or done == total):
                    elapsed = time.time() - started
                    rate = done / max(elapsed, 1e-9)
                    remaining = (total - done) / max(rate, 1e-9)
                    LOGGER.info(
                        "  %s: %d/%d fits (%.0f%%), %.0fs elapsed, ~%.0fs left",
                        dataset.name, done, total, 100 * done / total, elapsed, remaining,
                    )

    if not records:
        raise RuntimeError(f"No results produced for {dataset.name}.")

    LOGGER.info("%s finished in %.1f min", dataset.name, (time.time() - started) / 60)
    return pd.DataFrame(records), pd.DataFrame(tuning_records)


def collect_test_predictions(dataset: Dataset, protocol: Protocol,
                             model_names: list[str], calibrator_names: list[str],
                             *, seed_index: int = 0) -> pd.DataFrame:
    """Re-run one seed, keeping every individual prediction.

    Reliability diagrams and decision curves need the predictions themselves,
    not the summary metrics, so this collects them for a single seed. Saving
    them also means a reader can add a new metric later without refitting
    anything.
    """
    dataset = _cap_rows(dataset, protocol.max_rows, protocol.base_seed)
    X, y, categorical = dataset.X, dataset.y, dataset.categorical
    seed = protocol.base_seed + seed_index
    splitter = StratifiedKFold(n_splits=protocol.n_splits, shuffle=True,
                               random_state=seed)

    rows: list[dict] = []
    for fold, (train_idx, test_idx) in enumerate(splitter.split(X, y)):
        X_train_all, y_train_all = X.iloc[train_idx], y[train_idx]
        X_test, y_test = X.iloc[test_idx], y[test_idx]
        X_fit, X_cal, y_fit, y_cal = train_test_split(
            X_train_all, y_train_all, test_size=protocol.calibration_frac,
            stratify=y_train_all, random_state=seed,
        )
        for model_name in model_names:
            spec = models_mod.get(model_name)
            fitted, _ = _tune(spec, X_fit, y_fit, categorical, protocol, seed)
            p_cal = fitted.predict_proba(X_cal)[:, 1]
            p_test = fitted.predict_proba(X_test)[:, 1]
            for calibrator_name in calibrator_names:
                calibrator = calib_mod.get(calibrator_name).fit(p_cal, y_cal)
                p_final = calibrator.transform(p_test)
                rows.append(pd.DataFrame({
                    "dataset": dataset.name,
                    "model": model_name,
                    "calibrator": calibrator_name,
                    "seed": seed,
                    "fold": fold,
                    "y_true": y_test,
                    "y_prob": p_final,
                }))
    return pd.concat(rows, ignore_index=True)
