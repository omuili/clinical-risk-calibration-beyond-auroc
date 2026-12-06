#!/usr/bin/env python3
"""Stage 2: run the cross-validation experiment.

    python scripts/02_run_experiments.py --profile quick   # minutes, for checking
    python scripts/02_run_experiments.py --profile full    # the reported protocol

Reads the prepared datasets from ``data/processed`` and writes, to ``results``:

    fold_metrics.csv      one row per (dataset, model, calibrator, seed, fold)
    tuning.csv            hyperparameters selected in each fold
    predictions.parquet   individual test predictions for one seed, for figures
    run_meta.json         protocol settings, library versions, timings

Saving the predictions means a reader can add a metric later without
refitting anything, which is also why the figures stage needs no models.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from calib import PROJECT_ROOT, __version__, load_config, setup_logging  # noqa: E402
from calib import calibration as calib_mod  # noqa: E402
from calib import models as models_mod  # noqa: E402
from calib.data import Dataset  # noqa: E402
from calib.experiment import Protocol, collect_test_predictions, run_dataset  # noqa: E402

LOGGER = logging.getLogger("experiment")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", default="quick", help="profile in config/experiment.yaml")
    parser.add_argument("--config", default="config/experiment.yaml")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--datasets", nargs="*", default=None,
                        help="prepared dataset names; default is all found")
    parser.add_argument("--models", nargs="*", default=None,
                        help="override the model list from the config")
    parser.add_argument("--calibrators", nargs="*", default=None)
    parser.add_argument("--tuning-metric", default=None,
                        help="override tuning objective, e.g. roc_auc for the "
                             "sensitivity analysis")
    parser.add_argument("--no-predictions", action="store_true",
                        help="skip saving individual predictions")
    return parser.parse_args()


def find_datasets(data_dir: Path, wanted: list[str] | None) -> list[Dataset]:
    """Load every prepared dataset in ``data_dir``."""
    datasets: list[Dataset] = []
    for meta_path in sorted(data_dir.glob("*_meta.json")):
        with meta_path.open() as handle:
            meta = json.load(handle)
        name = meta["name"]
        if wanted and name not in wanted and meta.get("source") not in wanted:
            continue
        stem = data_dir / name
        datasets.append(Dataset(
            name=name,
            X=pd.read_parquet(f"{stem}_X.parquet"),
            y=np.load(f"{stem}_y.npy"),
            categorical=meta.get("categorical", []),
            description=meta.get("description", ""),
        ))
    return datasets


def main() -> int:
    args = parse_args()
    setup_logging()
    config = load_config(args.config)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = find_datasets(data_dir, args.datasets)
    if not datasets:
        LOGGER.error("No prepared datasets in %s. Run scripts/01_prepare_data.py first.",
                     data_dir)
        return 1

    protocol = Protocol.from_config(config, args.profile)
    if args.tuning_metric:
        protocol.tuning_scoring = args.tuning_metric
        LOGGER.info("tuning objective overridden to %s", args.tuning_metric)

    requested = args.models or config.get("models", models_mod.available())
    model_names = [m for m in requested if m in models_mod.available()]
    skipped = [m for m in requested if m not in model_names]
    if skipped:
        LOGGER.warning("skipping unavailable models: %s (is xgboost installed?)",
                       ", ".join(skipped))
    calibrator_names = args.calibrators or config.get("calibrators",
                                                      calib_mod.available())

    LOGGER.info("profile %s: %d folds x %d seeds = %d fits per model per dataset",
                args.profile, protocol.n_splits, protocol.n_seeds, protocol.n_fits)
    LOGGER.info("models: %s", ", ".join(model_names))
    LOGGER.info("calibrators: %s", ", ".join(calibrator_names))
    LOGGER.info("datasets: %s", ", ".join(d.name for d in datasets))
    total = len(datasets) * len(model_names) * protocol.n_fits
    LOGGER.info("total model fits: %d (each tunes %d candidates)",
                total, protocol.tuning_n_iter if protocol.tuning_enabled else 0)

    started = time.time()
    all_metrics, all_tuning, all_predictions = [], [], []

    for dataset in datasets:
        LOGGER.info("=" * 68)
        LOGGER.info("%s", dataset.summary())
        metrics, tuning = run_dataset(dataset, protocol, model_names, calibrator_names)
        all_metrics.append(metrics)
        all_tuning.append(tuning)

        if not args.no_predictions:
            LOGGER.info("collecting predictions for figures (one seed)")
            all_predictions.append(collect_test_predictions(
                dataset, protocol, model_names, calibrator_names, seed_index=0))

    metrics_frame = pd.concat(all_metrics, ignore_index=True)
    metrics_frame.to_csv(out_dir / "fold_metrics.csv", index=False)
    LOGGER.info("wrote %s (%d rows)", out_dir / "fold_metrics.csv", len(metrics_frame))

    tuning_frame = pd.concat(all_tuning, ignore_index=True)
    if not tuning_frame.empty:
        tuning_frame.to_csv(out_dir / "tuning.csv", index=False)
        LOGGER.info("wrote %s", out_dir / "tuning.csv")

    if all_predictions:
        predictions = pd.concat(all_predictions, ignore_index=True)
        predictions.to_parquet(out_dir / "predictions.parquet", index=False)
        LOGGER.info("wrote %s (%d rows)", out_dir / "predictions.parquet",
                    len(predictions))

    elapsed = time.time() - started
    meta = {
        "package_version": __version__,
        "profile": args.profile,
        "protocol": {
            "n_splits": protocol.n_splits,
            "n_seeds": protocol.n_seeds,
            "base_seed": protocol.base_seed,
            "tuning_enabled": protocol.tuning_enabled,
            "tuning_n_iter": protocol.tuning_n_iter,
            "tuning_inner_splits": protocol.tuning_inner_splits,
            "tuning_scoring": protocol.tuning_scoring,
            "calibration_frac": protocol.calibration_frac,
            "max_rows": protocol.max_rows,
            "ece_bins": protocol.ece_bins,
            "ece_strategy": protocol.ece_strategy,
        },
        "models": model_names,
        "calibrators": calibrator_names,
        "datasets": [
            {"name": d.name, "n_rows": d.n_rows, "n_features": d.n_features,
             "prevalence": round(d.prevalence, 5)} for d in datasets
        ],
        "elapsed_seconds": round(elapsed, 1),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            **_library_versions(),
        },
    }
    with (out_dir / "run_meta.json").open("w") as handle:
        json.dump(meta, handle, indent=2)

    LOGGER.info("=" * 68)
    LOGGER.info("done in %.1f min", elapsed / 60)
    LOGGER.info("next: python scripts/03_analyze.py")
    return 0


def _library_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in ("numpy", "pandas", "sklearn", "scipy", "xgboost", "matplotlib"):
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except ImportError:
            versions[name] = "not installed"
    return versions


if __name__ == "__main__":
    raise SystemExit(main())
