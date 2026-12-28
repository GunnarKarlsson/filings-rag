"""Ask / generate result shapes."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from filings_rag.retrieve.model import RetrievedChunk


class AnswerSupport(Enum):
    """How well the retrieved chunks support a grounded answer."""

    GROUNDED = "grounded"
    WEAK_EVIDENCE = "weak_evidence"
    NO_EVIDENCE = "no_evidence"


@dataclass(frozen=True)
class Citation:
    citation_id: int
    chunk_id: str
    company_key: str
    company_name: str
    section_id: str
    item: str
    chunk_index: int
    sec_url: str
    fiscal_year: int | None
    score: float


@dataclass(frozen=True)
class AskResult:
    question: str
    answer: str
    support: AnswerSupport
    citations: tuple[Citation, ...]
    retrieved: tuple[RetrievedChunk, ...]
    company_key: str | None
    model: str | None
