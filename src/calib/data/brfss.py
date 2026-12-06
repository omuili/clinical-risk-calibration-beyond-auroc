"""BRFSS loader.

The Behavioral Risk Factor Surveillance System is an annual CDC telephone
survey. One year arrives as a single zipped SAS transport file with roughly
400,000 respondents and 300+ variables, so this loader keeps only the
variables named in the config and optionally draws a stratified subsample.

The outcome is self-reported: whether a respondent has ever been told by a
health professional that they have diabetes. That is weaker than the
lab-confirmed NHANES outcome, which is why both datasets are used -- the
contrast between a measured and a reported outcome is informative in itself.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .download import DownloadError, download_and_extract
from .nhanes import Dataset, _read_xpt

LOGGER = logging.getLogger(__name__)


def load(config: dict, raw_dir: Path, *, force: bool = False) -> Dataset:
    """Download and clean one BRFSS year."""
    spec = config["brfss"]
    year = spec["year"]
    raw_dir = Path(raw_dir) / "brfss"
    url = f"{spec['base_url'].rstrip('/')}/{spec['archive']}"

    path = download_and_extract(
        url,
        archive_path=raw_dir / spec["archive"],
        member=spec["member"],
        out_dir=raw_dir,
        force=force,
    )

    frame = _read_xpt(path)
    LOGGER.info("BRFSS %s: %d respondents, %d variables", year, len(frame), frame.shape[1])

    target_spec = spec["target"]
    source = target_spec["source_var"]
    if source not in frame.columns:
        raise DownloadError(
            f"Outcome variable {source} not in the BRFSS {year} file. "
            f"Variable names change between years; check the codebook."
        )

    wanted = [c for c in spec["vars"] if c in frame.columns]
    missing = [c for c in spec["vars"] if c not in frame.columns]
    if missing:
        LOGGER.warning(
            "BRFSS %s: variables not present and skipped: %s", year, ", ".join(missing)
        )
    if not wanted:
        raise DownloadError("None of the configured BRFSS predictors were found.")

    frame = frame[[source] + wanted]

    # Outcome: keep only unambiguous yes/no, drop gestational, prediabetes,
    # don't know and refused.
    codes = pd.to_numeric(frame[source], errors="coerce")
    drop_codes = set(target_spec.get("drop_codes", []))
    positive = set(target_spec["positive_codes"])
    keep = codes.notna() & ~codes.isin(drop_codes)
    LOGGER.info(
        "outcome: dropping %d respondents with codes %s or missing",
        int((~keep).sum()), sorted(drop_codes),
    )
    frame = frame[keep]
    target = codes[keep].isin(positive).astype(int)

    features = frame.drop(columns=[source])

    # Map survey "don't know"/"refused" sentinels to missing.
    for column, sentinels in (spec.get("missing_codes") or {}).items():
        if column in features.columns:
            n_before = features[column].isna().sum()
            features[column] = pd.to_numeric(features[column], errors="coerce").replace(
                {float(code): np.nan for code in sentinels}
            )
            flagged = features[column].isna().sum() - n_before
            if flagged:
                LOGGER.info("%s: %d values mapped to missing", column, int(flagged))

    # BMI is stored multiplied by 100.
    if "_BMI5" in features.columns:
        features["_BMI5"] = pd.to_numeric(features["_BMI5"], errors="coerce") / 100.0
        features = features.rename(columns={"_BMI5": "bmi"})

    features, target = _subsample(features, target, spec)

    categorical = [c for c in spec.get("categorical", []) if c in features.columns]
    return Dataset(
        name=f"brfss_{year}",
        X=features.reset_index(drop=True),
        y=target.to_numpy(dtype=int),
        categorical=categorical,
        description=(
            f"BRFSS {year}. Outcome: self-reported diabetes diagnosis "
            f"({source} == 1); gestational diabetes and prediabetes excluded."
        ),
    )


def _subsample(features: pd.DataFrame, target: pd.Series,
               spec: dict) -> tuple[pd.DataFrame, pd.Series]:
    """Draw a class-stratified subsample if the config asks for one."""
    n = spec.get("subsample_n")
    if not n or len(features) <= n:
        return features, target

    seed = int(spec.get("subsample_seed", 0))
    rng = np.random.default_rng(seed)
    indices: list[np.ndarray] = []
    for label in (0, 1):
        pool = target.index[target == label].to_numpy()
        share = max(1, round(n * len(pool) / len(target)))
        share = min(share, len(pool))
        indices.append(rng.choice(pool, size=share, replace=False))

    selected = np.sort(np.concatenate(indices))
    LOGGER.info(
        "subsampled %d of %d respondents (stratified, seed=%d)",
        len(selected), len(features), seed,
    )
    return features.loc[selected], target.loc[selected]
