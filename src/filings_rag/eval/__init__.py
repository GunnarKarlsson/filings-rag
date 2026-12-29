"""Golden-set evaluation for retrieval, answers, citations, and refusals."""

from filings_rag.eval.golden import load_golden
from filings_rag.eval.model import (
    EvalReport,
    GoldenEvidence,
    GoldenItem,
    GoldenKind,
    ItemScore,
)
from filings_rag.eval.run import CitationEvalSkipped, format_eval_report, run_eval
from filings_rag.eval.score import (
    answer_matches,
    citation_present,
    compare_retrieval_hit,
    refuse_correct,
    retrieval_hit,
    summarize,
)

__all__ = [
    "CitationEvalSkipped",
    "EvalReport",
    "GoldenEvidence",
    "GoldenItem",
    "GoldenKind",
    "ItemScore",
    "answer_matches",
    "citation_present",
    "compare_retrieval_hit",
    "format_eval_report",
    "load_golden",
    "refuse_correct",
    "retrieval_hit",
    "run_eval",
    "summarize",
]
