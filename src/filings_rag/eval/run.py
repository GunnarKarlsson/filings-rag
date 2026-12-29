"""Run the golden eval over the local index."""

from __future__ import annotations

from pathlib import Path

from dataclasses import replace

from filings_rag.config import (
    ASK_TOP_K_DEFAULT,
    GOLDEN_PATH,
    QDRANT_COLLECTION,
    QDRANT_PATH,
    MissingChatCompletionsConfig,
    require_chat_completions_config,
)
from filings_rag.embed import TextEmbedder
from filings_rag.eval.golden import load_golden
from filings_rag.eval.model import EvalReport, ItemScore
from filings_rag.eval.score import citation_present, retrieval_hit, summarize
from filings_rag.generate import ask
from filings_rag.generate.client import ChatCompleter
from filings_rag.retrieve import resolve_company_key, retrieve


class CitationEvalSkipped(RuntimeError):
    """Ask/citation scoring needs Chat Completions settings."""


def run_eval(
    *,
    golden_path: Path = GOLDEN_PATH,
    top_k: int = ASK_TOP_K_DEFAULT,
    retrieve_only: bool = False,
    qdrant_path: Path = QDRANT_PATH,
    qdrant_collection: str = QDRANT_COLLECTION,
    embedder: TextEmbedder | None = None,
    completer: ChatCompleter | None = None,
) -> EvalReport:
    items = load_golden(golden_path)
    if embedder is None:
        embedder = TextEmbedder()

    run_ask = not retrieve_only
    if run_ask and completer is None:
        try:
            require_chat_completions_config()
        except MissingChatCompletionsConfig as exc:
            raise CitationEvalSkipped(
                f"{exc} Re-run with --retrieve-only to score retrieval without ask."
            ) from exc

    scores: list[ItemScore] = []
    for item in items:
        company_key = resolve_company_key(item.company)
        grounded = replace(item, company=company_key)
        hits = retrieve(
            item.question,
            company=company_key,
            top_k=top_k,
            qdrant_path=qdrant_path,
            qdrant_collection=qdrant_collection,
            embedder=embedder,
        )
        hit = retrieval_hit(grounded, hits)
        cited: bool | None = None
        if run_ask:
            result = ask(
                item.question,
                company=company_key,
                top_k=top_k,
                qdrant_path=qdrant_path,
                qdrant_collection=qdrant_collection,
                embedder=embedder,
                completer=completer,
            )
            cited = citation_present(result)
        scores.append(
            ItemScore(
                item_id=item.id,
                retrieval_hit=hit,
                citation_present=cited,
                retrieved_sections=tuple(h.section_id for h in hits),
            )
        )
    return summarize(scores)


def format_eval_report(report: EvalReport) -> str:
    lines = [
        f"items: {len(report.items)}",
        f"retrieval_hit_rate: {report.retrieval_hit_rate:.2%}",
    ]
    if report.citation_presence_rate is None:
        lines.append("citation_presence_rate: skipped")
    else:
        lines.append(f"citation_presence_rate: {report.citation_presence_rate:.2%}")
    lines.append("")
    for score in report.items:
        retrieve_mark = "hit" if score.retrieval_hit else "miss"
        if score.citation_present is None:
            cite_mark = "skip"
        else:
            cite_mark = "cited" if score.citation_present else "uncited"
        sections = ",".join(score.retrieved_sections) or "-"
        lines.append(
            f"{score.item_id}: retrieve={retrieve_mark}  citation={cite_mark}  "
            f"sections={sections}"
        )
    return "\n".join(lines) + "\n"
