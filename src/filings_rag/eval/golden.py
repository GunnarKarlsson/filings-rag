"""Load the golden question set."""

from __future__ import annotations

import json
from pathlib import Path

from filings_rag.config import GOLDEN_PATH
from filings_rag.eval.model import GoldenEvidence, GoldenItem, GoldenKind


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
            items.append(_item_from_row(row))
        except (KeyError, ValueError) as exc:
            raise ValueError(f"{path}:{line_no}: {exc}") from exc
    if not items:
        raise ValueError(f"Golden eval set is empty: {path}")
    return tuple(items)


def _item_from_row(row: dict) -> GoldenItem:
    kind = GoldenKind(str(row.get("kind") or GoldenKind.GROUNDED.value))
    evidence = _evidence_from_row(row, kind)
    if kind is GoldenKind.GROUNDED and len(evidence) != 1:
        raise ValueError("grounded items need exactly one company")
    if kind is GoldenKind.COMPARE and len(evidence) < 2:
        raise ValueError("compare items need at least two companies")
    return GoldenItem(
        id=str(row["id"]),
        question=str(row["question"]),
        kind=kind,
        evidence=evidence,
        answer_must_contain=tuple(row.get("answer_must_contain") or ()),
    )


def _evidence_from_row(row: dict, kind: GoldenKind) -> tuple[GoldenEvidence, ...]:
    raw_blocks = row.get("evidence")
    if raw_blocks:
        blocks = []
        for block in raw_blocks:
            blocks.append(
                GoldenEvidence(
                    company=str(block["company"]),
                    expected_section_ids=tuple(block.get("expected_section_ids") or ()),
                    must_contain=tuple(block.get("must_contain") or ()),
                )
            )
        return tuple(blocks)

    companies = row.get("companies")
    if companies:
        company_list = [str(c) for c in companies]
    elif row.get("company"):
        company_list = [str(row["company"])]
    else:
        company_list = []

    if kind is GoldenKind.REFUSE:
        return tuple(
            GoldenEvidence(company=company, expected_section_ids=(), must_contain=())
            for company in company_list
        )

    if not company_list:
        raise KeyError("company")
    if kind is GoldenKind.COMPARE:
        raise ValueError("compare items need an evidence list")
    return (
        GoldenEvidence(
            company=company_list[0],
            expected_section_ids=tuple(row.get("expected_section_ids") or ()),
            must_contain=tuple(row.get("must_contain") or ()),
        ),
    )
