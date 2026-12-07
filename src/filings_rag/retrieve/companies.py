"""Resolve a user company string to a local data/10k/ company key."""

from __future__ import annotations

from pathlib import Path

from filings_rag.config import FILINGS_10K_DIR

# Extra labels that should map onto folder keys (not a closed company list —
# unknown keys still resolve if they match a folder name).
_ALIASES: dict[str, str] = {
    "google": "google_alphabet",
    "alphabet": "google_alphabet",
    "goog": "google_alphabet",
    "fb": "meta",
    "facebook": "meta",
    "msft": "microsoft",
    "aapl": "apple",
    "amzn": "amazon",
    "nvda": "nvidia",
    "orcl": "oracle",
}


def list_company_keys(filings_dir: Path = FILINGS_10K_DIR) -> list[str]:
    if not filings_dir.is_dir():
        return []
    return sorted(
        p.name for p in filings_dir.iterdir() if p.is_dir() and any(p.glob("*/10k.htm"))
    )


def resolve_company_key(
    name: str,
    *,
    filings_dir: Path = FILINGS_10K_DIR,
) -> str:
    """
    Map a user-facing company name to a company_key under data/10k/.

    Accepts folder keys (nvidia), display-ish names (Apple), and a few tickers.
    """
    raw = name.strip()
    if not raw:
        raise ValueError("company name is empty")

    keys = list_company_keys(filings_dir)
    if not keys:
        raise FileNotFoundError(f"No local 10-Ks under {filings_dir}")

    normalized = raw.lower().replace(" ", "_").replace("-", "_")
    if normalized in keys:
        return normalized

    alias = _ALIASES.get(normalized) or _ALIASES.get(raw.lower())
    if alias and alias in keys:
        return alias

    # Loose contains: "google alphabet" → google_alphabet
    compact = normalized.replace("_", "")
    for key in keys:
        if key.replace("_", "") == compact:
            return key
        if compact in key.replace("_", "") or key.replace("_", "") in compact:
            return key

    raise ValueError(
        f"Unknown company {name!r}. Known keys: {', '.join(keys)}"
    )
