"""NHANES loader for the August 2021-August 2023 cycle.

The cycle is distributed as a set of SAS transport (``.xpt``) files, one per
examination or questionnaire component, which share the participant id
``SEQN``. This module downloads the components named in the config, merges them
on ``SEQN``, derives the outcome from glycohemoglobin, and returns a tidy frame.

The outcome is lab-confirmed diabetes: HbA1c >= 6.5%, the American Diabetes
Association diagnostic threshold. Using a measured value rather than a
self-reported diagnosis is the main reason to prefer NHANES here.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .download import DownloadError, download

LOGGER = logging.getLogger(__name__)


@dataclass
class Dataset:
    """A modelling-ready dataset."""

    name: str
    X: pd.DataFrame
    y: np.ndarray
    categorical: list[str]
    description: str

    @property
    def n_rows(self) -> int:
        return len(self.X)

    @property
    def n_features(self) -> int:
        return self.X.shape[1]

    @property
    def prevalence(self) -> float:
        return float(np.mean(self.y))

    def summary(self) -> str:
        n_pos = int(self.y.sum())
        return (
            f"{self.name}: {self.n_rows:,} rows x {self.n_features} features, "
            f"{n_pos:,} positive ({self.prevalence:.1%}), "
            f"{len(self.categorical)} categorical"
        )


def _read_xpt(path: Path) -> pd.DataFrame:
    """Read a SAS transport file into a frame."""
    frame = pd.read_sas(path, format="xport")
    # pandas may return byte strings for character columns.
    for column in frame.columns:
        if frame[column].dtype == object:
            frame[column] = frame[column].apply(
                lambda v: v.decode("utf-8", "ignore").strip() if isinstance(v, bytes) else v
            )
    return frame


def _select(frame: pd.DataFrame, wanted: list[str], source: str) -> pd.DataFrame:
    """Keep the requested columns, warning about any that are absent."""
    present = [c for c in wanted if c in frame.columns]
    missing = [c for c in wanted if c not in frame.columns]
    if missing:
        LOGGER.warning(
            "%s: variables not in file and skipped: %s. "
            "Check the CDC codebook for this cycle and fix config/datasets.yaml.",
            source, ", ".join(missing),
        )
    if "SEQN" not in present:
        raise DownloadError(f"{source}: SEQN column missing; cannot merge this file.")
    return frame[present]


def load(config: dict, raw_dir: Path, *, force: bool = False) -> Dataset:
    """Download, merge and clean the NHANES cycle described by ``config``."""
    spec = config["nhanes"]
    suffix = spec["suffix"]
    base_url = spec["base_url"].rstrip("/")
    raw_dir = Path(raw_dir) / "nhanes"

    merged: pd.DataFrame | None = None
    for stem, file_spec in spec["files"].items():
        filename = f"{stem}_{suffix}.xpt"
        url = f"{base_url}/{filename}"
        try:
            path = download(url, raw_dir / filename, force=force)
        except DownloadError as exc:
            if file_spec.get("required", False):
                raise
            LOGGER.warning("optional component %s unavailable, continuing: %s", stem, exc)
            continue

        frame = _select(_read_xpt(path), file_spec["vars"], stem)
        frame = frame.drop_duplicates(subset="SEQN")
        LOGGER.info("%-6s %6d rows, %2d vars", stem, len(frame), frame.shape[1])
        merged = frame if merged is None else merged.merge(frame, on="SEQN", how="left")

    if merged is None:
        raise DownloadError("No NHANES components could be loaded.")
    LOGGER.info("merged %d participants", len(merged))

    merged = _derive(merged, spec.get("derived", []))
    frame, target = _apply_target(merged, spec)
    frame = _apply_inclusion(frame, target, spec)
    target = target.loc[frame.index]

    drop = set(spec.get("leakage_exclude", [])) | {"SEQN"}
    features = frame.drop(columns=[c for c in drop if c in frame.columns])
    categorical = [c for c in spec.get("categorical", []) if c in features.columns]

    # NHANES codes "refused" and "don't know" as 7/9 (or 77/99) on several
    # questionnaire items. Left as-is they would be treated as real values.
    for column in categorical:
        features[column] = features[column].replace({7: np.nan, 9: np.nan,
                                                     77: np.nan, 99: np.nan})

    return Dataset(
        name="nhanes_2021_2023",
        X=features.reset_index(drop=True),
        y=target.to_numpy(dtype=int),
        categorical=categorical,
        description=(
            f"NHANES August 2021-August 2023. Outcome: HbA1c >= "
            f"{spec['target']['threshold']}% (lab-confirmed diabetes). "
            f"Adults aged {spec['inclusion']['min_age']}+."
        ),
    )


def _derive(frame: pd.DataFrame, derived: list[str]) -> pd.DataFrame:
    """Add computed columns, skipping any whose inputs are absent."""
    frame = frame.copy()
    recipes = {
        "systolic_mean": ["BPXOSY1", "BPXOSY2", "BPXOSY3"],
        "diastolic_mean": ["BPXODI1", "BPXODI2", "BPXODI3"],
    }
    for name in derived:
        sources = recipes.get(name)
        if sources is None:
            LOGGER.warning("unknown derived feature %r, skipped", name)
            continue
        available = [c for c in sources if c in frame.columns]
        if not available:
            LOGGER.warning("derived feature %r has no source columns, skipped", name)
            continue
        frame[name] = frame[available].mean(axis=1, skipna=True)
        frame = frame.drop(columns=available)
        LOGGER.info("derived %s from %s", name, ", ".join(available))
    return frame


def _apply_target(frame: pd.DataFrame, spec: dict) -> tuple[pd.DataFrame, pd.Series]:
    """Build the binary outcome from the configured source variable."""
    target_spec = spec["target"]
    source = target_spec["source_var"]
    if source not in frame.columns:
        raise DownloadError(
            f"Outcome variable {source} not found. It comes from the GHB "
            f"component; check that GHB_{spec['suffix']}.xpt downloaded."
        )

    values = pd.to_numeric(frame[source], errors="coerce")
    threshold = float(target_spec["threshold"])
    operator = target_spec.get("operator", ">=")
    if operator == ">=":
        target = (values >= threshold)
    elif operator == ">":
        target = (values > threshold)
    else:
        raise ValueError(f"unsupported target operator {operator!r}")

    # Keep NaN as NaN so that _apply_inclusion can drop unmeasured participants
    # rather than silently calling them negative.
    target = target.where(values.notna())
    return frame, target


def _apply_inclusion(frame: pd.DataFrame, target: pd.Series, spec: dict) -> pd.DataFrame:
    """Apply age and outcome-availability criteria, logging each step."""
    rules = spec.get("inclusion", {})
    mask = pd.Series(True, index=frame.index)
    start = len(frame)

    min_age = rules.get("min_age")
    if min_age is not None and "RIDAGEYR" in frame.columns:
        age_ok = pd.to_numeric(frame["RIDAGEYR"], errors="coerce") >= float(min_age)
        LOGGER.info("inclusion: age >= %s drops %d", min_age, int((~age_ok).sum()))
        mask &= age_ok.fillna(False)

    if rules.get("require_target", True):
        has_target = target.notna()
        LOGGER.info("inclusion: outcome measured drops %d", int((~has_target).sum()))
        mask &= has_target

    kept = frame[mask]
    LOGGER.info("analytic sample: %d of %d participants", len(kept), start)
    if kept.empty:
        raise DownloadError("Inclusion criteria removed every participant.")
    return kept
