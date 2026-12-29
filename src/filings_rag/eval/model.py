"""Golden eval item and score shapes."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class GoldenKind(Enum):
    """What a golden question is asking the system to do."""

    GROUNDED = "grounded"
    COMPARE = "compare"
    REFUSE = "refuse"


@dataclass(frozen=True)
class GoldenEvidence:
    """Company-scoped retrieval evidence for one golden question."""

    company: str
    expected_section_ids: tuple[str, ...]
    must_contain: tuple[str, ...]


@dataclass(frozen=True)
class GoldenItem:
    id: str
    question: str
    kind: GoldenKind
    evidence: tuple[GoldenEvidence, ...]
    answer_must_contain: tuple[str, ...]

    @property
    def company(self) -> str:
        if not self.evidence:
            return ""
        return self.evidence[0].company

    @property
    def companies(self) -> tuple[str, ...]:
        return tuple(block.company for block in self.evidence)

    @property
    def expected_section_ids(self) -> tuple[str, ...]:
        ids: list[str] = []
        for block in self.evidence:
            ids.extend(block.expected_section_ids)
        return tuple(ids)

    @property
    def must_contain(self) -> tuple[str, ...]:
        needles: list[str] = []
        for block in self.evidence:
            needles.extend(block.must_contain)
        return tuple(needles)


@dataclass(frozen=True)
class ItemScore:
    item_id: str
    retrieval_hit: bool | None
    citation_present: bool | None
    retrieved_sections: tuple[str, ...]
    answer_matched: bool | None = None
    refuse_correct: bool | None = None
    kind: GoldenKind = GoldenKind.GROUNDED


@dataclass(frozen=True)
class EvalReport:
    items: tuple[ItemScore, ...]
    retrieval_hit_rate: float
    citation_presence_rate: float | None
    answer_match_rate: float | None = None
    refuse_rate: float | None = None
