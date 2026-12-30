"""Grounded answers from retrieved 10-K chunks via Chat Completions."""

from filings_rag.generate.ask import ask, format_ask_result
from filings_rag.generate.client import (
    ChatCompleter,
    ChatCompletionsClient,
    ChatCompletionsError,
)
from filings_rag.generate.model import AnswerSupport, AskResult, AskRun, Citation

__all__ = [
    "AnswerSupport",
    "AskResult",
    "AskRun",
    "ChatCompleter",
    "ChatCompletionsClient",
    "ChatCompletionsError",
    "Citation",
    "ask",
    "format_ask_result",
]
