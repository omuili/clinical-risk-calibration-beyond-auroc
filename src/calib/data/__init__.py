"""Dataset loading."""

from __future__ import annotations

import logging
from pathlib import Path

from .nhanes import Dataset

LOGGER = logging.getLogger(__name__)

__all__ = ["Dataset", "load_dataset", "AVAILABLE"]

AVAILABLE = ("nhanes", "brfss", "synthetic")


def load_dataset(name: str, config: dict, raw_dir: Path, *,
                 force: bool = False, **kwargs) -> Dataset:
    """Load a dataset by name.

    ``nhanes`` and ``brfss`` download from cdc.gov; ``synthetic`` needs no
    network and is for testing only.
    """
    if name == "nhanes":
        from . import nhanes
        return nhanes.load(config, raw_dir, force=force)
    if name == "brfss":
        from . import brfss
        return brfss.load(config, raw_dir, force=force)
    if name == "synthetic":
        from . import synthetic
        return synthetic.make_clinical_like(**kwargs)
    raise ValueError(f"unknown dataset {name!r}; choose from {AVAILABLE}")
