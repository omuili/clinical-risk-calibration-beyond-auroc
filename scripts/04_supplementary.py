#!/usr/bin/env python3
"""Stage 4: supplementary analyses that require refitting models.

    python scripts/04_supplementary.py
    python scripts/04_supplementary.py --only weighting

Stages 2 and 3 never refit anything: stage 2 trains, stage 3 reads what stage
2 saved. Three analyses cannot be served that way because they need models
that were never fitted in the main protocol, so they live here.

    weighting   class_weight="balanced" against the unweighted model, to test
                whether handling imbalance that way buys discrimination and
                what it costs in calibration.
    importance  permutation importance, the drop in log loss when one column
                is shuffled. Comparable across model families, unlike a
                tree's impurity importance.
    curves      learning curves: training and validation log loss against the
                number of training rows, to show whether sample size is the
                binding constraint.

These run on a reduced protocol (``supplementary`` in config/experiment.yaml:
five folds, one seed, ten tuning candidates) because they are secondary and
the full protocol would take hours for results that are read qualitatively.
Say so when reporting them; do not present them beside the main tables as if
they came from the same number of folds.

Outputs:

    results/sup_class_weighting.csv
    results/sup_feature_importance.csv
    results/sup_learning_curves.csv
    figures/<dataset>_fig9_feature_importance.png
    figures/<dataset>_fig10_learning_curves.png
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from dataclasses import replace as dataclass_replace

from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from calib import PROJECT_ROOT, load_config, setup_logging  # noqa: E402
from calib import figures, metrics  # noqa: E402
from calib import models as models_mod  # noqa: E402
from calib.data import Dataset  # noqa: E402
from calib.experiment import Protocol, _cap_rows, _tune  # noqa: E402
from calib.preprocess import make_pipeline  # noqa: E402

LOGGER = logging.getLogger("supplementary")

#: Models whose scikit-learn estimator accepts ``class_weight``. The MLP does
#: not, and neither does it accept sample weights in ``fit``, so it cannot
#: join this comparison; XGBoost uses ``scale_pos_weight`` instead and is
#: handled separately.
CLASS_WEIGHT_MODELS = ("logistic_regression", "decision_tree", "random_forest")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--figures-dir", default="figures")
    parser.add_argument("--config", default="config/experiment.yaml")
    parser.add_argument("--profile", default="supplementary")
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--only", nargs="*", default=None,
                        choices=["weighting", "importance", "curves"],
                        help="run only these analyses (default: all three)")
    parser.add_argument("--importance-repeats", type=int, default=5)
    parser.add_argument("--curve-folds", type=int, default=3)
    return parser.parse_args()


def find_datasets(data_dir: Path, wanted: list[str] | None) -> list[Dataset]:
    """Load prepared datasets written by scripts/01_prepare_data.py."""
    import json

    datasets: list[Dataset] = []
    for meta_path in sorted(data_dir.glob("*_meta.json")):
        meta = json.loads(meta_path.read_text())
        name = meta["name"]
        if wanted and not any(w in name for w in wanted):
            continue
        stem = meta_path.name.removesuffix("_meta.json")
        datasets.append(Dataset(
            name=name,
            X=pd.read_parquet(data_dir / f"{stem}_X.parquet"),
            y=np.load(data_dir / f"{stem}_y.npy"),
            categorical=meta.get("categorical", []),
            description=meta.get("description", ""),
        ))
    return datasets


def _weighted_spec(name: str, y_train: np.ndarray):
    """A ModelSpec identical to ``name`` but with balanced class weighting.

    Returning a spec rather than an estimator means the weighted arm goes
    through exactly the same tuning as the unweighted one, so the comparison
    is between two tuned models and not between two sets of defaults.
    """
    spec = models_mod.get(name)

    if name in CLASS_WEIGHT_MODELS:
        def factory(seed: int, _spec=spec):
            estimator = _spec.factory(seed)
            estimator.set_params(class_weight="balanced")
            return estimator
        return dataclass_replace(spec, factory=factory)

    if name == "gradient_boosting":
        n_positive = int((y_train == 1).sum())
        n_negative = int((y_train == 0).sum())
        if n_positive == 0:
            return None
        ratio = n_negative / n_positive

        def factory(seed: int, _spec=spec, _ratio=ratio):
            estimator = _spec.factory(seed)
            # XGBoost's equivalent of balanced weighting: the ratio that
            # makes total positive and negative weight equal.
            estimator.set_params(scale_pos_weight=_ratio)
            return estimator
        return dataclass_replace(spec, factory=factory)

    # The MLP accepts neither class_weight nor sample weights in fit, so it
    # cannot take part. That is itself worth reporting: the usual remedy for
    # imbalance is simply unavailable for this model family in scikit-learn.
    return None


def run_weighting(dataset: Dataset, protocol: Protocol) -> pd.DataFrame:
    """Compare balanced class weighting against no weighting, fold by fold."""
    splitter = StratifiedKFold(n_splits=protocol.n_splits, shuffle=True,
                               random_state=protocol.base_seed)
    rows: list[dict] = []

    for fold, (train_idx, test_idx) in enumerate(splitter.split(dataset.X, dataset.y)):
        X_train = dataset.X.iloc[train_idx]
        y_train = dataset.y[train_idx]
        X_test = dataset.X.iloc[test_idx]
        y_test = dataset.y[test_idx]

        for name in models_mod.REGISTRY:
            variants = {"unweighted": models_mod.get(name),
                        "balanced": _weighted_spec(name, y_train)}
            for variant, spec in variants.items():
                if spec is None:
                    continue
                fitted, _ = _tune(spec, X_train, y_train, dataset.categorical,
                                  protocol, protocol.base_seed)
                p = fitted.predict_proba(X_test)[:, 1]
                scores = metrics.evaluate(y_test, p, n_bins=protocol.ece_bins,
                                          strategy=protocol.ece_strategy)
                rows.append({"dataset": dataset.name, "model": name,
                             "weighting": variant, "fold": fold, **scores})
    return pd.DataFrame(rows)


def run_importance(dataset: Dataset, protocol: Protocol,
                   n_repeats: int) -> pd.DataFrame:
    """Permutation importance on a held-out fold, in log-loss units."""
    X_train, X_test, y_train, y_test = train_test_split(
        dataset.X, dataset.y, test_size=0.25, stratify=dataset.y,
        random_state=protocol.base_seed)

    rows: list[dict] = []
    for name in models_mod.REGISTRY:
        spec = models_mod.get(name)
        pipeline, _ = _tune(spec, X_train, y_train, dataset.categorical,
                            protocol, protocol.base_seed)
        # Permuting the raw column, before the pipeline, keeps the measure in
        # terms of the variables a reader knows rather than one-hot columns.
        result = permutation_importance(
            pipeline, X_test, y_test, scoring="neg_log_loss",
            n_repeats=n_repeats, random_state=protocol.base_seed, n_jobs=1)
        for column, mean, std in zip(X_test.columns, result.importances_mean,
                                     result.importances_std):
            # permutation_importance reports baseline minus permuted score.
            # With neg_log_loss as the scorer that difference is already the
            # increase in log loss caused by destroying the column, so a
            # positive value means the model was using it. No sign flip.
            rows.append({"dataset": dataset.name, "model": name,
                         "feature": column,
                         "importance_mean": float(mean),
                         "importance_std": float(std)})
    return pd.DataFrame(rows)


def run_curves(dataset: Dataset, protocol: Protocol, n_folds: int) -> pd.DataFrame:
    """Training and validation log loss against training-set size."""
    fractions = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
    splitter = StratifiedKFold(n_splits=max(2, n_folds), shuffle=True,
                               random_state=protocol.base_seed)
    rng = np.random.default_rng(protocol.base_seed)

    records: list[dict] = []
    for fold, (train_idx, test_idx) in enumerate(splitter.split(dataset.X, dataset.y)):
        if fold >= n_folds:
            break
        X_test = dataset.X.iloc[test_idx]
        y_test = dataset.y[test_idx]

        # Hyperparameters are tuned once per fold on the full training set
        # and then held fixed across the sizes. Re-tuning at every size would
        # confound two effects -- more rows and a differently shaped model --
        # and a learning curve is meant to isolate the first.
        tuned_params: dict[str, dict] = {}
        for name in models_mod.REGISTRY:
            spec = models_mod.get(name)
            _, params = _tune(spec, dataset.X.iloc[train_idx], dataset.y[train_idx],
                              dataset.categorical, protocol, protocol.base_seed)
            tuned_params[name] = params

        for fraction in fractions:
            size = max(50, int(len(train_idx) * fraction))
            subset = (train_idx if fraction >= 1.0
                      else rng.choice(train_idx, size=size, replace=False))
            X_train = dataset.X.iloc[subset]
            y_train = dataset.y[subset]
            if len(np.unique(y_train)) < 2:
                continue

            for name in models_mod.REGISTRY:
                spec = models_mod.get(name)
                pipeline = make_pipeline(spec.build(protocol.base_seed), X_train,
                                         dataset.categorical,
                                         scale=spec.needs_scaling)
                if tuned_params.get(name):
                    pipeline.set_params(**tuned_params[name])
                pipeline.fit(X_train, y_train)
                records.append({
                    "dataset": dataset.name, "model": name, "fold": fold,
                    "n_train": len(X_train),
                    "train_log_loss": metrics.evaluate(
                        y_train, pipeline.predict_proba(X_train)[:, 1])["log_loss"],
                    "valid_log_loss": metrics.evaluate(
                        y_test, pipeline.predict_proba(X_test)[:, 1])["log_loss"],
                })

    per_fold = pd.DataFrame(records)
    if per_fold.empty:
        return per_fold
    out = (per_fold.groupby(["dataset", "model", "n_train"], as_index=False)
           .agg(train_log_loss=("train_log_loss", "mean"),
                valid_log_loss=("valid_log_loss", "mean"),
                valid_log_loss_std=("valid_log_loss", "std"),
                n_folds=("fold", "nunique")))
    return out.fillna({"valid_log_loss_std": 0.0})


def main() -> int:
    args = parse_args()
    setup_logging()
    config = load_config(args.config)
    protocol = Protocol.from_config(config, args.profile)

    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    figures_dir = Path(args.figures_dir)
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir
    if not results_dir.is_absolute():
        results_dir = PROJECT_ROOT / results_dir
    if not figures_dir.is_absolute():
        figures_dir = PROJECT_ROOT / figures_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    datasets = find_datasets(data_dir, args.datasets)
    if not datasets:
        LOGGER.error("No prepared datasets in %s. Run scripts/01_prepare_data.py "
                     "first.", data_dir)
        return 1

    wanted = set(args.only or ["weighting", "importance", "curves"])
    LOGGER.info("profile %s: %d folds, tuning %s", args.profile,
                protocol.n_splits, "on" if protocol.tuning_enabled else "off")
    LOGGER.info("datasets: %s", ", ".join(d.name for d in datasets))
    LOGGER.info("analyses: %s", ", ".join(sorted(wanted)))

    weighting, importance, curves = [], [], []
    started = time.time()

    for dataset in datasets:
        # Both arms of the weighting comparison are tuned, so this stage
        # costs roughly twice a main-protocol fold. The cap keeps it to
        # minutes on the largest dataset; it is recorded in the dataset
        # description so the report cannot quietly claim the full n.
        dataset = _cap_rows(dataset, protocol.max_rows, protocol.base_seed)
        LOGGER.info("=" * 68)
        LOGGER.info("%s: %s rows x %d features, %.1f%% positive", dataset.name,
                    f"{dataset.n_rows:,}", dataset.X.shape[1],
                    100 * dataset.prevalence)

        if "weighting" in wanted:
            t0 = time.time()
            weighting.append(run_weighting(dataset, protocol))
            LOGGER.info("  class weighting done in %.1f min", (time.time() - t0) / 60)

        if "importance" in wanted:
            t0 = time.time()
            table = run_importance(dataset, protocol, args.importance_repeats)
            importance.append(table)
            LOGGER.info("  permutation importance done in %.1f min",
                        (time.time() - t0) / 60)
            try:
                figures.feature_importance(
                    table, figures_dir / f"{dataset.name}_fig9_feature_importance.png",
                    dataset=dataset.name)
            except Exception as exc:
                LOGGER.warning("  importance figure failed: %s", exc)

        if "curves" in wanted:
            t0 = time.time()
            table = run_curves(dataset, protocol, args.curve_folds)
            curves.append(table)
            LOGGER.info("  learning curves done in %.1f min", (time.time() - t0) / 60)
            try:
                figures.learning_curves(
                    table, figures_dir / f"{dataset.name}_fig10_learning_curves.png",
                    dataset=dataset.name)
            except Exception as exc:
                LOGGER.warning("  learning curve figure failed: %s", exc)

    for frames, filename in ((weighting, "sup_class_weighting.csv"),
                             (importance, "sup_feature_importance.csv"),
                             (curves, "sup_learning_curves.csv")):
        if not frames:
            continue
        table = pd.concat(frames, ignore_index=True)
        path = results_dir / filename
        table.to_csv(path, index=False)
        LOGGER.info("wrote %s (%d rows)", path.name, len(table))

    LOGGER.info("=" * 68)
    LOGGER.info("done in %.1f min", (time.time() - started) / 60)
    if weighting:
        _report_weighting(pd.concat(weighting, ignore_index=True))
    return 0


def _report_weighting(table: pd.DataFrame) -> None:
    """Print the weighting comparison, which is the one read as a result."""
    summary = (table.groupby(["dataset", "model", "weighting"], as_index=False)
               .agg(roc_auc=("roc_auc", "mean"),
                    log_loss=("log_loss", "mean"),
                    slope=("calibration_slope", "mean"),
                    intercept=("calibration_intercept", "mean"),
                    mean_predicted=("mean_predicted", "mean")))
    pivot = summary.pivot_table(
        index=["dataset", "model"], columns="weighting",
        values=["roc_auc", "log_loss", "slope", "intercept", "mean_predicted"])
    print()
    print("Class weighting: balanced against unweighted")
    print(pivot.round(4).to_string())
    print()
    print("Read the columns together. Balanced weighting that leaves AUROC "
          "unchanged has bought no ability to tell patients apart, because "
          "re-weighting the classes does not reorder them. What it does "
          "change is the level: mean predicted risk rises towards 0.5 and "
          "the intercept moves away from 0, which is why log loss gets "
          "worse. The slope can stay near 1 throughout, so a report that "
          "quotes only the slope will miss the damage entirely.")


if __name__ == "__main__":
    raise SystemExit(main())
