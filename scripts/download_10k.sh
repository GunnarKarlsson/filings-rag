#!/usr/bin/env bash
# One-shot bootstrap: fetch provided 10-K HTML URLs into data/10k/.
# Not part of the app CLI — run once (or again after editing the company list).
set -euo pipefail

PROJECT_ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
COMPANY_LIST="${1:-$PROJECT_ROOT_DIR/companies/companies_list.yaml}"
DESTINATION_DIR="$PROJECT_ROOT_DIR/data/10k"
# SEC fair-access: identify the project and include a contact email.
USER_AGENT="FilingsRAG research filings-rag@example.com"

if [[ ! -f "$COMPANY_LIST" ]]; then
  echo "Company list not found: $COMPANY_LIST" >&2
  exit 1
fi

mkdir -p "$DESTINATION_DIR"

count=0
while IFS=$'\t' read -r company_key url; do
  if [[ -z "$company_key" || -z "$url" ]]; then
    echo "Company list row is missing key or url" >&2
    exit 1
  fi

  # .../data/{cik}/{accession}/{filename}
  if [[ ! "$url" =~ /Archives/edgar/data/([^/]+)/([^/]+)/([^/]+)$ ]]; then
    echo "Unrecognized EDGAR URL shape: $url" >&2
    exit 1
  fi
  cik="${BASH_REMATCH[1]}"
  accession="${BASH_REMATCH[2]}"
  primary_document="${BASH_REMATCH[3]}"

  dest_dir="$DESTINATION_DIR/$company_key/$accession"
  dest_htm="$dest_dir/10k.htm"
  dest_meta="$dest_dir/meta.json"
  mkdir -p "$dest_dir"

  echo "Fetching $company_key ← $url"
  curl -fsSL \
    -A "$USER_AGENT" \
    -o "$dest_htm" \
    "$url"

  # Reject empty / obvious error pages
  size="$(wc -c < "$dest_htm" | tr -d ' ')"
  if [[ "$size" -lt 10000 ]]; then
    echo "Download looks too small (${size} bytes) for $company_key — check User-Agent / URL" >&2
    exit 1
  fi

  cat > "$dest_meta" <<EOF
{
  "company_key": "$company_key",
  "cik": "$cik",
  "accession": "$accession",
  "primary_document": "$primary_document",
  "sec_url": "$url"
}
EOF

  echo "  → $dest_htm ($size bytes)"
  count=$((count + 1))
  # Be polite to EDGAR
  sleep 0.5
done < <(
  cd "$PROJECT_ROOT_DIR"
  uv run python - "$COMPANY_LIST" <<'PY'
import re
import sys
from pathlib import Path

import yaml

path = Path(sys.argv[1])
raw = yaml.safe_load(path.read_text(encoding="utf-8"))
if not isinstance(raw, dict) or not isinstance(raw.get("companies"), list):
    raise SystemExit(f"{path}: expected a companies: list")

seen: set[str] = set()
for index, row in enumerate(raw["companies"], start=1):
    if not isinstance(row, dict):
        raise SystemExit(f"{path}: companies[{index}] must be a mapping")
    key = str(row.get("key") or "").strip()
    url = str(row.get("url") or "").strip()
    if not key or not url:
        raise SystemExit(f"{path}: companies[{index}] needs key and url")
    if not re.fullmatch(r"[a-z0-9_-]+", key):
        raise SystemExit(f"{path}: companies[{index}] key {key!r} is not a folder-safe key")
    if key in seen:
        raise SystemExit(f"{path}: duplicate company key {key!r}")
    seen.add(key)
    print(f"{key}\t{url}")
PY
)

if [[ "$count" -eq 0 ]]; then
  echo "No filings downloaded from $COMPANY_LIST" >&2
  exit 1
fi

echo "Done. Downloaded $count filing(s) under $DESTINATION_DIR"
