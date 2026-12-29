"""Scoring helpers for retrieval hits and citation presence."""

from __future__ import annotations

from filings_rag.eval.model import EvalReport, GoldenItem, ItemScore
from filings_rag.generate.model import AskResult
from filings_rag.retrieve.model import RetrievedChunk


def retrieval_hit(
    item: GoldenItem,
    hits: list[RetrievedChunk] | tuple[RetrievedChunk, ...],
) -> bool:
    """True when top-k chunks are from the named company and contain the expected evidence."""
    if not hits:
        return False
    if any(hit.company_key != item.company for hit in hits):
        return False
    if item.must_contain:
        blob = "\n".join(hit.text for hit in hits)
        return all(needle in blob for needle in item.must_contain)
    if item.expected_section_ids:
        return any(hit.section_id in item.expected_section_ids for hit in hits)
    return True


def citation_present(result: AskResult) -> bool:
    """True when ask returned at least one citation drawn from the retrieved set."""
    if not result.citations:
        return False
    retrieved_ids = {hit.chunk_id for hit in result.retrieved}
    return all(citation.chunk_id in retrieved_ids for citation in result.citations)


def summarize(scores: list[ItemScore] | tuple[ItemScore, ...]) -> EvalReport:
    if not scores:
        raise ValueError("no eval scores")
    retrieval_hits = sum(1 for score in scores if score.retrieval_hit)
    cited = [score.citation_present for score in scores if score.citation_present is not None]
    citation_rate = (sum(1 for flag in cited if flag) / len(cited)) if cited else None
    return EvalReport(
        items=tuple(scores),
        retrieval_hit_rate=retrieval_hits / len(scores),
        citation_presence_rate=citation_rate,
    )
