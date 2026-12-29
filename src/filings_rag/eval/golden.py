"""Load the golden question set."""

from __future__ import annotations

import json
from pathlib import Path

from filings_rag.config import GOLDEN_PATH
from filings_rag.eval.model import GoldenItem


def load_golden(path: Path = GOLDEN_PATH) -> tuple[GoldenItem, ...]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing golden eval set: {path}")
    items: list[GoldenItem] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
        try:
            items.append(
                GoldenItem(
                    id=str(row["id"]),
                    question=str(row["question"]),
                    company=str(row["company"]),
                    expected_section_ids=tuple(row.get("expected_section_ids") or ()),
                    must_contain=tuple(row.get("must_contain") or ()),
                )
            )
        except KeyError as exc:
            raise ValueError(f"{path}:{line_no}: missing field {exc}") from exc
    if not items:
        raise ValueError(f"Golden eval set is empty: {path}")
    return tuple(items)
