"""Retrieve result shapes."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievedChunk:
    score: float
    chunk_id: str
    company_key: str
    company_name: str
    accession_number: str
    section_id: str
    item: str
    chunk_index: int
    text: str
    sec_url: str
    fiscal_year: int | None
