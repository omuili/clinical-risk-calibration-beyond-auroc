"""Comparing tree-based and neural models for clinical risk prediction.

A comparative study of five model families on recent CDC clinical data, scored
on discrimination and on calibration, before and after post-hoc recalibration.

Package layout:

    calib.data          dataset loaders (NHANES, BRFSS, synthetic)
    calib.preprocess    leakage-safe preprocessing pipelines
    calib.models        the five model families and their search spaces
    calib.calibration   raw, Platt, isotonic and beta calibration maps
    calib.metrics       discrimination, calibration and clinical utility
    calib.experiment    the cross-validation protocol
    calib.analysis      paired tests with Holm correction, summary tables
    calib.figures       the five reported figures
"""

from __future__ import annotations

import logging
from pathlib import Path

__version__ = "1.0.0"

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent.parent


def load_config(path: str | Path) -> dict:
    """Read a YAML config file."""
    import yaml

    path = Path(path)
    if not path.is_absolute() and not path.exists():
        candidate = PROJECT_ROOT / path
        if candidate.exists():
            path = candidate
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")
    with path.open() as handle:
        return yaml.safe_load(handle)


def setup_logging(level: int = logging.INFO) -> None:
    """Configure console logging once, in a readable format."""
    root = logging.getLogger()
    if root.handlers:
        root.setLevel(level)
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(
        "%(asctime)s  %(levelname)-7s %(message)s", datefmt="%H:%M:%S"
    ))
    root.addHandler(handler)
    root.setLevel(level)
    # These libraries are chatty at INFO level and say nothing useful here.
    for noisy in ("matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


__all__ = ["__version__", "PROJECT_ROOT", "load_config", "setup_logging"]
