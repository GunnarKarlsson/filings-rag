"""Golden-set evaluation for retrieval and citations."""

from filings_rag.eval.golden import load_golden
from filings_rag.eval.model import EvalReport, GoldenItem, ItemScore
from filings_rag.eval.run import CitationEvalSkipped, format_eval_report, run_eval
from filings_rag.eval.score import citation_present, retrieval_hit, summarize

__all__ = [
    "CitationEvalSkipped",
    "EvalReport",
    "GoldenItem",
    "ItemScore",
    "citation_present",
    "format_eval_report",
    "load_golden",
    "retrieval_hit",
    "run_eval",
    "summarize",
]
