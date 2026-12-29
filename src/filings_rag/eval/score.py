"""Scoring helpers for retrieval hits, citations, answers, and refusals."""

from __future__ import annotations

from filings_rag.eval.model import (
    EvalReport,
    GoldenEvidence,
    GoldenItem,
    GoldenKind,
    ItemScore,
)
from filings_rag.generate.model import AnswerSupport, AskResult
from filings_rag.retrieve.model import RetrievedChunk

_REFUSE_MARKERS = (
    "cannot answer",
    "cannot give a confident answer",
    "do not contain enough",
    "does not contain enough",
    "not enough information",
    "not in the retrieved",
    "unable to answer",
    "i don't know",
    "not in the filings",
    "not in the provided",
    "no matching filing excerpts",
    "do not provide",
    "does not provide",
    "do not contain",
    "does not contain",
    "do not include",
    "does not include",
    "do not mention",
    "does not mention",
)


def retrieval_hit(
    item: GoldenItem,
    hits: list[RetrievedChunk] | tuple[RetrievedChunk, ...],
) -> bool:
    """True when top-k chunks are from the named company and contain the expected evidence."""
    if item.kind is GoldenKind.REFUSE:
        raise ValueError("refuse items are not scored as retrieval hits")
    if len(item.evidence) != 1:
        raise ValueError("retrieval_hit expects a single-company grounded item")
    return evidence_hit(item.evidence[0], hits)


def evidence_hit(
    evidence: GoldenEvidence,
    hits: list[RetrievedChunk] | tuple[RetrievedChunk, ...],
) -> bool:
    """True when hits stay inside the evidence company and contain the expected text."""
    if not hits:
        return False
    if any(hit.company_key != evidence.company for hit in hits):
        return False
    if evidence.must_contain:
        blob = "\n".join(hit.text for hit in hits)
        return all(needle in blob for needle in evidence.must_contain)
    if evidence.expected_section_ids:
        return any(hit.section_id in evidence.expected_section_ids for hit in hits)
    return True


def compare_retrieval_hit(
    item: GoldenItem,
    hits_by_company: dict[str, list[RetrievedChunk] | tuple[RetrievedChunk, ...]],
) -> bool:
    """True when each compared company retrieves its own expected evidence."""
    if item.kind is not GoldenKind.COMPARE:
        raise ValueError("compare_retrieval_hit expects a compare item")
    for evidence in item.evidence:
        hits = hits_by_company.get(evidence.company) or ()
        if not evidence_hit(evidence, hits):
            return False
    return True


def citation_present(result: AskResult) -> bool:
    """True when ask returned at least one citation drawn from the retrieved set."""
    if not result.citations:
        return False
    retrieved_ids = {hit.chunk_id for hit in result.retrieved}
    return all(citation.chunk_id in retrieved_ids for citation in result.citations)


def answer_matches(item: GoldenItem, result: AskResult) -> bool | None:
    """True when the ask answer contains the expected figures or phrases."""
    if item.kind is GoldenKind.REFUSE or not item.answer_must_contain:
        return None
    return all(needle in result.answer for needle in item.answer_must_contain)


def refuse_correct(result: AskResult) -> bool:
    """True when ask hedges instead of giving a grounded invented answer."""
    if result.support in {AnswerSupport.WEAK_EVIDENCE, AnswerSupport.NO_EVIDENCE}:
        return True
    text = result.answer.lower()
    return any(marker in text for marker in _REFUSE_MARKERS)


def summarize(scores: list[ItemScore] | tuple[ItemScore, ...]) -> EvalReport:
    if not scores:
        raise ValueError("no eval scores")
    retrieved = [score.retrieval_hit for score in scores if score.retrieval_hit is not None]
    if not retrieved:
        raise ValueError("no retrieval scores")
    cited = [score.citation_present for score in scores if score.citation_present is not None]
    matched = [score.answer_matched for score in scores if score.answer_matched is not None]
    refused = [score.refuse_correct for score in scores if score.refuse_correct is not None]
    citation_rate = (sum(1 for flag in cited if flag) / len(cited)) if cited else None
    answer_rate = (sum(1 for flag in matched if flag) / len(matched)) if matched else None
    refuse_rate = (sum(1 for flag in refused if flag) / len(refused)) if refused else None
    return EvalReport(
        items=tuple(scores),
        retrieval_hit_rate=sum(1 for flag in retrieved if flag) / len(retrieved),
        citation_presence_rate=citation_rate,
        answer_match_rate=answer_rate,
        refuse_rate=refuse_rate,
    )
