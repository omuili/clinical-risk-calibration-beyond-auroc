#!/usr/bin/env python3
"""Stage 1: download, clean and cache the datasets.

    python scripts/01_prepare_data.py                      # both CDC datasets
    python scripts/01_prepare_data.py --datasets nhanes    # one of them
    python scripts/01_prepare_data.py --datasets synthetic # no network needed

Outputs, per dataset, under ``data/processed``:

    <name>_X.parquet       predictors
    <name>_y.npy           outcome
    <name>_meta.json       row and feature counts, prevalence, categorical columns
    <name>_variables.csv   per-variable missingness and summary statistics

The variables table is what Section 5 of the report describes as the data
preparation summary; reporting missingness per variable is required by the
TRIPOD+AI checklist.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from calib import PROJECT_ROOT, load_config, setup_logging  # noqa: E402
from calib.data import load_dataset  # noqa: E402
from calib.preprocess import describe  # noqa: E402

LOGGER = logging.getLogger("prepare")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=["nhanes", "brfss"],
                        choices=["nhanes", "brfss", "synthetic"],
                        help="which datasets to prepare")
    parser.add_argument("--config", default="config/datasets.yaml")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--force", action="store_true",
                        help="re-download even if the raw file is cached")
    parser.add_argument("--synthetic-rows", type=int, default=6000,
                        help="rows for the synthetic dataset")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    setup_logging()
    config = load_config(args.config)

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    if not raw_dir.is_absolute():
        raw_dir = PROJECT_ROOT / raw_dir
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    prepared, failed = [], []
    for name in args.datasets:
        LOGGER.info("=" * 68)
        LOGGER.info("preparing %s", name)
        LOGGER.info("=" * 68)
        kwargs = {"n_rows": args.synthetic_rows} if name == "synthetic" else {}
        try:
            dataset = load_dataset(name, config, raw_dir, force=args.force, **kwargs)
        except Exception as exc:
            LOGGER.error("could not prepare %s: %s", name, exc)
            failed.append((name, str(exc)))
            continue

        stem = out_dir / dataset.name
        dataset.X.to_parquet(f"{stem}_X.parquet", index=False)
        np.save(f"{stem}_y.npy", dataset.y)

        variables = describe(dataset.X, dataset.y, dataset.categorical)
        variables.to_csv(f"{stem}_variables.csv", index=False)

        meta = {
            "name": dataset.name,
            "source": name,
            "description": dataset.description,
            "n_rows": dataset.n_rows,
            "n_features": dataset.n_features,
            "n_positive": int(dataset.y.sum()),
            "prevalence": round(dataset.prevalence, 5),
            "categorical": dataset.categorical,
            "features": list(dataset.X.columns),
        }
        with open(f"{stem}_meta.json", "w") as handle:
            json.dump(meta, handle, indent=2)

        LOGGER.info("%s", dataset.summary())
        LOGGER.info("wrote %s_{X.parquet,y.npy,meta.json,variables.csv}", stem.name)
        prepared.append(dataset)

    LOGGER.info("=" * 68)
    for dataset in prepared:
        LOGGER.info("ready: %s", dataset.summary())
    for name, message in failed:
        LOGGER.warning("failed: %s (%s)", name, message.splitlines()[0])

    if not prepared:
        LOGGER.error("Nothing was prepared.")
        LOGGER.error("If downloads failed, this machine may not reach cdc.gov. "
                     "Try '--datasets synthetic' to check the pipeline offline.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
