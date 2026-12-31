"""Parse and check citation ids against the retrieved set."""

from __future__ import annotations

import re

from filings_rag.generate.model import Citation
from filings_rag.retrieve.model import RetrievedChunk

_CITATION_RE = re.compile(r"\[(\d+)\]")
CITATION_SNIPPET_CHARS = 160


def citation_snippet(text: str, *, limit: int = CITATION_SNIPPET_CHARS) -> str:
    """Short prefix of a cited chunk, with whitespace collapsed for printing."""
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[:limit].rstrip() + "…"


def extract_citation_ids(answer: str) -> list[int]:
    seen: list[int] = []
    for match in _CITATION_RE.finditer(answer):
        n = int(match.group(1))
        if n not in seen:
            seen.append(n)
    return seen


def valid_citation_ids(answer: str, hit_count: int) -> list[int]:
    return [n for n in extract_citation_ids(answer) if 1 <= n <= hit_count]


def strip_invalid_citations(answer: str, hit_count: int) -> str:
    def _keep(match: re.Match[str]) -> str:
        n = int(match.group(1))
        if 1 <= n <= hit_count:
            return match.group(0)
        return ""

    cleaned = _CITATION_RE.sub(_keep, answer)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r" +([.,;:])", r"\1", cleaned)
    return cleaned.strip()


def citations_from_hits(
    ids: list[int],
    hits: list[RetrievedChunk] | tuple[RetrievedChunk, ...],
) -> tuple[Citation, ...]:
    out: list[Citation] = []
    for n in ids:
        if not (1 <= n <= len(hits)):
            continue
        hit = hits[n - 1]
        out.append(
            Citation(
                citation_id=n,
                chunk_id=hit.chunk_id,
                company_key=hit.company_key,
                company_name=hit.company_name,
                section_id=hit.section_id,
                item=hit.item,
                chunk_index=hit.chunk_index,
                sec_url=hit.sec_url,
                fiscal_year=hit.fiscal_year,
                score=hit.score,
                snippet=citation_snippet(hit.text),
            )
        )
    return tuple(out)
