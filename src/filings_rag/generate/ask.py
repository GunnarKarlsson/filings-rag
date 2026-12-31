"""Retrieve locally, then answer with Chat Completions and checked citations."""

from __future__ import annotations

from pathlib import Path

from filings_rag.config import (
    ASK_CONTEXT_CHARS,
    ASK_MIN_SCORE,
    ASK_TOP_K_DEFAULT,
    QDRANT_COLLECTION,
    QDRANT_PATH,
    chat_completions_api_key,
    chat_completions_api_url,
    chat_completions_model,
)
from filings_rag.embed import TextEmbedder
from filings_rag.generate.citations import (
    citations_from_hits,
    strip_invalid_citations,
    valid_citation_ids,
)
from filings_rag.generate.client import ChatCompleter, ChatCompletionsClient
from filings_rag.generate.model import AnswerSupport, AskResult, AskRun
from filings_rag.generate.plaintext import to_plain_text
from filings_rag.generate.prompt import build_messages, fit_hits_to_budget
from filings_rag.retrieve import (
    infer_company_key,
    infer_company_keys,
    resolve_company_key,
    retrieve,
)
from filings_rag.retrieve.model import RetrievedChunk

_NO_EVIDENCE = (
    "I cannot answer from the retrieved 10-K text. "
    "No matching filing excerpts were found."
)
_WEAK_EVIDENCE = (
    "The retrieved filing excerpts are a weak match for this question, "
    "so I cannot give a confident answer from the 10-Ks."
)
_UNCITED = (
    "The model answer did not cite any retrieved excerpt, "
    "so it is not treated as grounded in the 10-Ks."
)


def _retrieve_ask_hits(
    question: str,
    *,
    company: str | None,
    section_id: str | None,
    top_k: int,
    qdrant_path: Path,
    qdrant_collection: str,
    embedder: TextEmbedder | None,
) -> tuple[list[RetrievedChunk], str | None]:
    """
    Retrieve chunks for ask.

    An explicit company filters to that company. A question that names two or
    more local companies retrieves once per company and concatenates the hits.
    """
    retrieve_kwargs = dict(
        section_id=section_id,
        top_k=top_k,
        qdrant_path=qdrant_path,
        qdrant_collection=qdrant_collection,
        embedder=embedder,
    )
    if company is not None and company.strip():
        company_key = resolve_company_key(company)
        return (
            retrieve(question, company=company_key, **retrieve_kwargs),
            company_key,
        )

    company_key = infer_company_key(question)
    if company_key is not None:
        return (
            retrieve(question, company=company_key, **retrieve_kwargs),
            company_key,
        )

    named = infer_company_keys(question)
    if len(named) >= 2:
        hits: list[RetrievedChunk] = []
        for key in named:
            hits.extend(retrieve(question, company=key, **retrieve_kwargs))
        return hits, None

    return retrieve(question, company=None, **retrieve_kwargs), None


def _require_ask_completions_config(model: str | None) -> None:
    """Key and URL are always required. Env model is required only without --model."""
    chat_completions_api_key()
    chat_completions_api_url()
    if model is None or not model.strip():
        chat_completions_model()


def ask(
    question: str,
    *,
    company: str | None = None,
    section_id: str | None = None,
    top_k: int = ASK_TOP_K_DEFAULT,
    model: str | None = None,
    qdrant_path: Path = QDRANT_PATH,
    qdrant_collection: str = QDRANT_COLLECTION,
    embedder: TextEmbedder | None = None,
    completer: ChatCompleter | None = None,
    min_score: float = ASK_MIN_SCORE,
    run: AskRun = AskRun.ANSWER,
    context_chars: int = ASK_CONTEXT_CHARS,
) -> AskResult:
    text = question.strip()
    if not text:
        raise ValueError("question is empty")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if context_chars < 1:
        raise ValueError("context_chars must be >= 1")
    model_override = model.strip() if model is not None and model.strip() else None
    match run:
        case AskRun.ANSWER:
            if completer is None:
                _require_ask_completions_config(model_override)
        case AskRun.RETRIEVE_ONLY:
            pass

    hits, company_key = _retrieve_ask_hits(
        text,
        company=company,
        section_id=section_id,
        top_k=top_k,
        qdrant_path=qdrant_path,
        qdrant_collection=qdrant_collection,
        embedder=embedder,
    )
    retrieved = tuple(hits)

    match run:
        case AskRun.RETRIEVE_ONLY:
            return AskResult(
                question=text,
                answer="",
                support=(
                    AnswerSupport.NO_EVIDENCE
                    if not hits
                    else AnswerSupport.WEAK_EVIDENCE
                ),
                citations=(),
                retrieved=retrieved,
                company_key=company_key,
                model=None,
                run=AskRun.RETRIEVE_ONLY,
            )
        case AskRun.ANSWER:
            pass

    if not hits:
        return AskResult(
            question=text,
            answer=_NO_EVIDENCE,
            support=AnswerSupport.NO_EVIDENCE,
            citations=(),
            retrieved=(),
            company_key=company_key,
            model=None,
        )

    top_score = max(hit.score for hit in hits)
    weak = top_score < min_score
    if weak:
        return AskResult(
            question=text,
            answer=_WEAK_EVIDENCE,
            support=AnswerSupport.WEAK_EVIDENCE,
            citations=(),
            retrieved=retrieved,
            company_key=company_key,
            model=None,
        )

    prompt_hits, dropped_chunks = fit_hits_to_budget(hits, max_chars=context_chars)
    prompt_retrieved = tuple(prompt_hits)

    if completer is None:
        completer = ChatCompletionsClient(model=model_override)
    model_name = (
        model_override
        or getattr(completer, "model", None)
        or chat_completions_model()
    )
    messages = build_messages(text, prompt_hits, weak_evidence=False)
    raw = completer.complete(messages)
    cleaned = to_plain_text(strip_invalid_citations(raw, len(prompt_hits)))
    cited_ids = valid_citation_ids(cleaned, len(prompt_hits))
    if not cited_ids:
        return AskResult(
            question=text,
            answer=_UNCITED,
            support=AnswerSupport.WEAK_EVIDENCE,
            citations=(),
            retrieved=prompt_retrieved,
            company_key=company_key,
            model=str(model_name),
            dropped_chunks=dropped_chunks,
        )

    return AskResult(
        question=text,
        answer=cleaned,
        support=AnswerSupport.GROUNDED,
        citations=citations_from_hits(cited_ids, prompt_hits),
        retrieved=prompt_retrieved,
        company_key=company_key,
        model=str(model_name),
        dropped_chunks=dropped_chunks,
    )


def format_ask_result(result: AskResult) -> str:
    lines = [result.answer, ""]
    if result.citations:
        lines.append("Citations:")
        for citation in result.citations:
            year = (
                f" FY{citation.fiscal_year}" if citation.fiscal_year is not None else ""
            )
            name = citation.company_name or citation.company_key
            lines.append(
                f"  [{citation.citation_id}] {name}{year}  "
                f"{citation.section_id}  {citation.sec_url}"
            )
            if citation.snippet:
                lines.append(f"      {citation.snippet}")
        lines.append("")
    elif result.retrieved:
        lines.append("Retrieved excerpts (not cited):")
        for i, hit in enumerate(result.retrieved, start=1):
            year = f" FY{hit.fiscal_year}" if hit.fiscal_year is not None else ""
            lines.append(
                f"  [{i}] {hit.company_key}{year}  {hit.section_id}  "
                f"score={hit.score:.4f}"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
