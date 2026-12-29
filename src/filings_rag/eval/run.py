"""Run the golden eval over the local index."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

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
from filings_rag.eval.model import (
    EvalReport,
    GoldenItem,
    GoldenKind,
    ItemScore,
)
from filings_rag.eval.score import (
    answer_matches,
    citation_present,
    compare_retrieval_hit,
    refuse_correct,
    retrieval_hit,
    summarize,
)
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
        grounded = _resolve_item(item)
        hits, hit = _retrieve_for_item(
            grounded,
            top_k=top_k,
            qdrant_path=qdrant_path,
            qdrant_collection=qdrant_collection,
            embedder=embedder,
        )
        cited: bool | None = None
        matched: bool | None = None
        refused: bool | None = None
        if run_ask:
            result = ask(
                grounded.question,
                company=_ask_company(grounded),
                top_k=top_k,
                qdrant_path=qdrant_path,
                qdrant_collection=qdrant_collection,
                embedder=embedder,
                completer=completer,
            )
            if grounded.kind is GoldenKind.REFUSE:
                refused = refuse_correct(result)
            else:
                cited = citation_present(result)
                matched = answer_matches(grounded, result)
        scores.append(
            ItemScore(
                item_id=item.id,
                retrieval_hit=hit,
                citation_present=cited,
                retrieved_sections=tuple(h.section_id for h in hits),
                answer_matched=matched,
                refuse_correct=refused,
                kind=grounded.kind,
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
    if report.answer_match_rate is None:
        lines.append("answer_match_rate: skipped")
    else:
        lines.append(f"answer_match_rate: {report.answer_match_rate:.2%}")
    if report.refuse_rate is None:
        lines.append("refuse_rate: skipped")
    else:
        lines.append(f"refuse_rate: {report.refuse_rate:.2%}")
    lines.append("")
    for score in report.items:
        if score.retrieval_hit is None:
            retrieve_mark = "n/a"
        else:
            retrieve_mark = "hit" if score.retrieval_hit else "miss"
        if score.citation_present is None:
            cite_mark = "skip"
        else:
            cite_mark = "cited" if score.citation_present else "uncited"
        extras: list[str] = []
        if score.answer_matched is not None:
            extras.append("answer=match" if score.answer_matched else "answer=miss")
        if score.refuse_correct is not None:
            extras.append("refuse=ok" if score.refuse_correct else "refuse=fail")
        extra = ("  " + "  ".join(extras)) if extras else ""
        sections = ",".join(score.retrieved_sections) or "-"
        lines.append(
            f"{score.item_id}: kind={score.kind.value}  retrieve={retrieve_mark}  "
            f"citation={cite_mark}{extra}  sections={sections}"
        )
    return "\n".join(lines) + "\n"


def _resolve_item(item: GoldenItem) -> GoldenItem:
    evidence = tuple(
        replace(block, company=resolve_company_key(block.company))
        if block.company
        else block
        for block in item.evidence
    )
    return replace(item, evidence=evidence)


def _ask_company(item: GoldenItem) -> str | None:
    if item.kind is GoldenKind.COMPARE:
        return None
    if len(item.companies) == 1:
        return item.companies[0]
    return None


def _retrieve_for_item(
    item: GoldenItem,
    *,
    top_k: int,
    qdrant_path: Path,
    qdrant_collection: str,
    embedder: TextEmbedder,
) -> tuple[list, bool | None]:
    retrieve_kwargs = dict(
        top_k=top_k,
        qdrant_path=qdrant_path,
        qdrant_collection=qdrant_collection,
        embedder=embedder,
    )
    if item.kind is GoldenKind.REFUSE:
        company = item.company or None
        hits = retrieve(item.question, company=company, **retrieve_kwargs)
        return hits, None
    if item.kind is GoldenKind.COMPARE:
        hits_by_company: dict[str, list] = {}
        shown: list = []
        for block in item.evidence:
            company_hits = retrieve(
                item.question, company=block.company, **retrieve_kwargs
            )
            hits_by_company[block.company] = company_hits
            shown.extend(company_hits)
        return shown, compare_retrieval_hit(item, hits_by_company)
    hits = retrieve(item.question, company=item.company, **retrieve_kwargs)
    return hits, retrieval_hit(item, hits)
