"""Load / parse the ICD-10-CM catalogue into a parquet cache (execute-plan §5).

Primary data source is the CMS "ICD-10-CM Code Descriptions" plain-text order file
(the ``icd10cm_codes_YYYY.txt`` form: ``<code><whitespace><long description>``, decimal removed).
We re-insert the dot after the 3rd char for display (``E119`` -> ``"E11.9"``).

Resilience: if the CMS download is fragile/offline, fall back to the ``simple_icd_10_cm``
pip package (``get_all_codes()`` + ``get_description()``). Either way the result is cached to
``data/icd10cm_catalogue.parquet`` with columns ``code`` (dotted), ``description``.

Nothing here touches real PHI — ICD-10-CM is a public, redistributable code list.
"""

from __future__ import annotations

import logging
import re
import urllib.request
from pathlib import Path

import pandas as pd

from auto_medical_coder.config import get_settings

log = logging.getLogger(__name__)

# CMS "Code Descriptions in Tabular Order" zips. The archive contains
# ``icd10cm_codes_YYYY.txt`` (``<code><ws><long description>``, decimal removed),
# which is exactly the format execute-plan §5 expects. Prefer the latest FY.
_CMS_CANDIDATES = [
    "https://www.cms.gov/files/zip/2027-code-descriptions-tabular-order.zip",
    "https://www.cms.gov/files/zip/2026-code-descriptions-tabular-order.zip",
    "https://www.cms.gov/files/zip/2025-code-descriptions-tabular-order.zip",
    "https://www.cms.gov/files/zip/2024-code-descriptions-tabular-order-updated-02/01/2024.zip",
]

_CODE_RE = re.compile(r"^([A-Z0-9]{3,7})\s+(.*)$")


def dot_code(raw: str) -> str:
    """Re-insert the decimal after the 3rd char (CMS strips it): ``"E119"`` -> ``"E11.9"``.

    Codes shorter than 4 chars (3-char categories with no suffix) are returned unchanged.
    """
    s = raw.strip()
    return f"{s[:3]}.{s[3:]}" if len(s) > 3 else s


def load_catalogue(path: str | Path | None = None, *, force_refresh: bool = False) -> pd.DataFrame:
    """Return the catalogue as a DataFrame with columns ``code`` (dotted), ``description``.

    Builds/refreshes the parquet cache at ``catalogue_path`` (env) on first use or when
    ``force_refresh`` is set. The returned frame is sorted by code and has a unique index.
    """
    s = get_settings()
    p = Path(path or s.catalogue_path)
    if p.exists() and not force_refresh:
        df = pd.read_parquet(p)
    else:
        df = _build_catalogue()
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p, index=False)
        log.info("catalogue cached -> %s (%d codes)", p, len(df))
    # keep the in-memory copy tidy
    return df.sort_values("code").reset_index(drop=True)


def _build_catalogue() -> pd.DataFrame:
    """Try CMS download first, then ``simple_icd_10_cm``, then raise."""
    rows = _try_cms()
    if rows is None:
        log.warning("CMS download unavailable; falling back to simple_icd_10_cm package")
        rows = _try_simple_icd()
    if not rows:
        raise RuntimeError("could not obtain ICD-10-CM catalogue from any source")
    df = pd.DataFrame(rows, columns=["code", "description"])
    df = df.drop_duplicates(subset="code").reset_index(drop=True)
    return df


def _try_cms() -> list[tuple[str, str]] | None:
    """Download + parse the CMS descriptions file. Returns None on any failure."""
    import io
    import zipfile

    for url in _CMS_CANDIDATES:
        try:
            log.info("fetching %s", url)
            with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310 — trusted CMS URL
                data = resp.read()
        except Exception as exc:  # noqa: BLE001 — network is best-effort
            log.warning("CMS fetch failed (%s): %s", url, exc)
            continue

        # zipfile or plain text?
        text: str
        if url.endswith(".zip") or data[:2] == b"PK":
            try:
                with zipfile.ZipFile(io.BytesIO(data)) as zf:
                    # find the *codes* txt (not the order/PCS file)
                    names = [n for n in zf.namelist() if re.search(r"codes.*\.txt$", n, re.I)]
                    if not names:
                        names = [n for n in zf.namelist() if n.lower().endswith(".txt")]
                    if not names:
                        continue
                    text = zf.read(names[0]).decode("utf-8", errors="replace")
            except Exception as exc:  # noqa: BLE001
                log.warning("CMS zip parse failed: %s", exc)
                continue
        else:
            text = data.decode("utf-8", errors="replace")

        rows = _parse_cms_text(text)
        if rows:
            return rows
    return None


def _parse_cms_text(text: str) -> list[tuple[str, str]]:
    """Parse ``<code><ws><description>`` lines into dotted ``(code, description)`` tuples."""
    rows: list[tuple[str, str]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = _CODE_RE.match(line)
        if not m:
            continue
        raw_code, desc = m.group(1), m.group(2).strip()
        if not desc:
            continue
        # ICD-10-CM codes are alphanumeric, 3-7 chars (without dot). Filter obvious junk.
        if not re.fullmatch(r"[A-Z0-9]{3,7}", raw_code):
            continue
        rows.append((dot_code(raw_code), desc))
    return rows


def _try_simple_icd() -> list[tuple[str, str]] | None:
    """Fallback: the ``simple_icd_10_cm`` pip package (bundles/fetches the code list)."""
    try:
        import simple_icd_10_cm as sicd  # local import — optional dependency
    except Exception as exc:  # noqa: BLE001
        log.error("simple_icd_10_cm unavailable: %s", exc)
        return None
    try:
        codes = sicd.get_all_codes()
    except Exception as exc:  # noqa: BLE001
        log.error("simple_icd_10_cm.get_all_codes() failed: %s", exc)
        return None
    rows: list[tuple[str, str]] = []
    for code in codes:
        try:
            desc = sicd.get_description(code)
        except Exception:  # noqa: BLE001
            continue
        if desc:
            rows.append((dot_code(code.replace(".", "")), desc))
    return rows


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    df = load_catalogue()
    print(f"loaded {len(df)} codes")
    print(df.head())
