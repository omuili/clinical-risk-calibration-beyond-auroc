"""Download helpers with on-disk caching.

Downloads are cached under ``data/raw`` so that re-running a script does not
re-fetch anything. Nothing here needs credentials: both NHANES and BRFSS are
open public-domain releases from the CDC.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

LOGGER = logging.getLogger(__name__)

# www.cdc.gov, which serves BRFSS, sits behind a CDN with bot detection that
# inspects the TLS handshake, not just the headers. Do not set a browser user
# agent here: a Chrome user agent arriving over curl's or urllib's handshake is
# a clearer bot signature than either client identifying itself honestly, and
# measured against the live host it turns a working 206 into a 403. Plain curl
# is accepted; plain urllib is not, so curl is tried first and urllib is the
# fallback for machines without it. wwwn.cdc.gov (NHANES) accepts either.
_TIMEOUT = 600


class DownloadError(RuntimeError):
    """Raised when a file cannot be retrieved."""


def _curl_available() -> bool:
    return shutil.which("curl") is not None


def _fetch_with_curl(url: str, tmp: Path) -> None:
    """Fetch ``url`` to ``tmp`` using curl. Raises DownloadError on failure."""
    cmd = ["curl", "--silent", "--show-error", "--location", "--fail",
           "--retry", "3", "--retry-delay", "2",
           "--max-time", str(_TIMEOUT), "--output", str(tmp), url]

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=_TIMEOUT + 60)
    except subprocess.TimeoutExpired as exc:
        raise DownloadError(f"curl timed out after {_TIMEOUT}s on {url}") from exc

    if proc.returncode != 0:
        message = (proc.stderr or "").strip() or f"curl exit {proc.returncode}"
        raise DownloadError(f"curl failed on {url}: {message}")


def _fetch_with_urllib(url: str, tmp: Path) -> None:
    """Fetch ``url`` to ``tmp`` using the standard library."""
    try:
        with urllib.request.urlopen(url, timeout=_TIMEOUT) as response:
            if response.status != 200:
                raise DownloadError(f"HTTP {response.status} for {url}")
            with tmp.open("wb") as handle:
                shutil.copyfileobj(response, handle)
    except urllib.error.HTTPError as exc:
        hint = {
            404: ("The file name or cycle suffix has changed. Check the CDC "
                  "page for the cycle and update config/datasets.yaml."),
            403: ("The CDC CDN refused this client. Installing curl lets this "
                  "script get through, since the CDN accepts curl but not "
                  "urllib; otherwise download the file in a browser and save "
                  "it to the path named below."),
        }.get(exc.code, "Check the URL in config/datasets.yaml.")
        raise DownloadError(f"HTTP {exc.code} for {url}.\n{hint}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise DownloadError(
            f"Could not reach {url}: {exc}.\n"
            "This step needs internet access to cdc.gov. Some managed networks "
            "and sandboxes block it; run on a normal connection or in Colab."
        ) from exc


def download(url: str, dest: Path, *, force: bool = False) -> Path:
    """Fetch ``url`` to ``dest``, skipping the request if the file is present."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        LOGGER.info("cached  %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    LOGGER.info("fetching %s", url)

    fetchers = [("curl", _fetch_with_curl)] if _curl_available() else []
    fetchers.append(("urllib", _fetch_with_urllib))

    errors = []
    for label, fetch in fetchers:
        try:
            fetch(url, tmp)
        except DownloadError as exc:
            tmp.unlink(missing_ok=True)
            errors.append(f"{label}: {exc}")
            continue
        break
    else:
        raise DownloadError(
            f"Could not download {url}.\n" + "\n".join(errors) + "\n\n"
            f"Last resort: open the URL in a browser and save the file to\n"
            f"  {dest}\n"
            "Re-running will then use that copy without re-downloading."
        )

    if not tmp.exists() or tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        raise DownloadError(f"{url} returned an empty file.")

    tmp.replace(dest)
    LOGGER.info("saved   %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)
    return dest


def download_and_extract(url: str, archive_path: Path, member: str,
                         out_dir: Path, *, force: bool = False) -> Path:
    """Download a zip archive and extract one member from it.

    BRFSS ships its annual file as a zip containing a single ``.XPT``. The
    member name carries a trailing space in some years, so an exact match is
    tried first and a suffix match second.
    """
    archive_path = Path(archive_path)
    out_dir = Path(out_dir)
    download(url, archive_path, force=force)

    with zipfile.ZipFile(archive_path) as zf:
        names = zf.namelist()
        target = None
        if member in names:
            target = member
        else:
            stripped = member.strip()
            for name in names:
                if name.strip() == stripped:
                    target = name
                    break
        if target is None:
            raise DownloadError(
                f"{member!r} not found in {archive_path.name}. "
                f"Archive contains: {names}. Update 'member' in config/datasets.yaml."
            )

        out_path = out_dir / target.strip()
        if out_path.exists() and out_path.stat().st_size > 0 and not force:
            LOGGER.info("cached  %s", out_path.name)
            return out_path

        out_dir.mkdir(parents=True, exist_ok=True)
        LOGGER.info("extracting %s", target.strip())
        with zf.open(target) as src, out_path.open("wb") as dst:
            shutil.copyfileobj(src, dst)

    return out_path
