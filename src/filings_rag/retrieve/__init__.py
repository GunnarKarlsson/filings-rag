"""Local retrieval over indexed 10-K chunks: dense, BM25, and the fused default."""

from filings_rag.retrieve.companies import (
    infer_company_key,
    infer_company_keys,
    list_company_keys,
    resolve_company_key,
)
from filings_rag.retrieve.hybrid import RetrieveKind, retrieve, search
from filings_rag.retrieve.model import RetrievedChunk

__all__ = [
    "RetrieveKind",
    "RetrievedChunk",
    "infer_company_key",
    "infer_company_keys",
    "list_company_keys",
    "resolve_company_key",
    "retrieve",
    "search",
]
