"""Golden eval item and score shapes."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GoldenItem:
    id: str
    question: str
    company: str
    expected_section_ids: tuple[str, ...]
    must_contain: tuple[str, ...]


@dataclass(frozen=True)
class ItemScore:
    item_id: str
    retrieval_hit: bool
    citation_present: bool | None
    retrieved_sections: tuple[str, ...]


@dataclass(frozen=True)
class EvalReport:
    items: tuple[ItemScore, ...]
    retrieval_hit_rate: float
    citation_presence_rate: float | None
