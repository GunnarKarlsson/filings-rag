"""One-shot bootstrap: fetch YAML company-list 10-K URLs into data/10k/."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COMPANY_LIST = PROJECT_ROOT / "companies" / "companies_list.yaml"
DESTINATION_DIR = PROJECT_ROOT / "data" / "10k"
USER_AGENT = "FilingsRAG research filings-rag@example.com"
EDGAR_URL = re.compile(r"/Archives/edgar/data/([^/]+)/([^/]+)/([^/]+)$")
MIN_HTML_BYTES = 10_000


def load_companies(path: Path) -> list[tuple[str, str]]:
    if not path.is_file():
        raise SystemExit(f"Company list not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("companies"), list):
        raise SystemExit(f"{path}: expected a companies: list")

    rows: list[tuple[str, str]] = []
    seen: set[str] = set()
    for index, row in enumerate(raw["companies"], start=1):
        if not isinstance(row, dict):
            raise SystemExit(f"{path}: companies[{index}] must be a mapping")
        key = str(row.get("key") or "").strip()
        url = str(row.get("url") or "").strip()
        if not key or not url:
            raise SystemExit(f"{path}: companies[{index}] needs key and url")
        if not re.fullmatch(r"[a-z0-9_-]+", key):
            raise SystemExit(
                f"{path}: companies[{index}] key {key!r} is not a folder-safe key"
            )
        if key in seen:
            raise SystemExit(f"{path}: duplicate company key {key!r}")
        seen.add(key)
        rows.append((key, url))
    if not rows:
        raise SystemExit(f"No filings downloaded from {path}")
    return rows


def download_one(company_key: str, url: str) -> None:
    match = EDGAR_URL.search(url)
    if match is None:
        raise SystemExit(f"Unrecognized EDGAR URL shape: {url}")
    cik, accession, primary_document = match.groups()

    dest_dir = DESTINATION_DIR / company_key / accession
    dest_htm = dest_dir / "10k.htm"
    dest_meta = dest_dir / "meta.json"
    dest_dir.mkdir(parents=True, exist_ok=True)

    print(f"Fetching {company_key} ← {url}")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request) as response:
            body = response.read()
    except urllib.error.URLError as exc:
        raise SystemExit(f"Download failed for {company_key}: {exc}") from exc

    dest_htm.write_bytes(body)
    size = dest_htm.stat().st_size
    if size < MIN_HTML_BYTES:
        raise SystemExit(
            f"Download looks too small ({size} bytes) for {company_key} — "
            "check User-Agent / URL"
        )

    dest_meta.write_text(
        json.dumps(
            {
                "company_key": company_key,
                "cik": cik,
                "accession": accession,
                "primary_document": primary_document,
                "sec_url": url,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"  → {dest_htm} ({size} bytes)")


def main() -> None:
    companies = load_companies(COMPANY_LIST)
    DESTINATION_DIR.mkdir(parents=True, exist_ok=True)
    for index, (company_key, url) in enumerate(companies):
        download_one(company_key, url)
        if index < len(companies) - 1:
            time.sleep(0.5)
    print(f"Done. Downloaded {len(companies)} filing(s) under {DESTINATION_DIR}")


if __name__ == "__main__":
    main()
