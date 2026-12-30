"""BM25 keyword retrieve over the SQLite catalog (no LLM)."""

from pathlib import Path

from filings_rag.config import CATALOG_PATH
from filings_rag.retrieve.companies import resolve_company_key
from filings_rag.retrieve.model import RetrievedChunk
from filings_rag.store.bm25 import Bm25Store


def retrieve_bm25(
    query: str,
    *,
    company: str | None = None,
    section_id: str | None = None,
    top_k: int = 5,
    catalog_path: Path = CATALOG_PATH,
) -> list[RetrievedChunk]:
    """
    Return the top keyword matches from the catalog's FTS5 index.

    When company is set, resolve it to a company_key and filter search.
    Each score is a BM25 value, higher is better. It is on a different scale
    from the cosine score that dense retrieve returns.
    """
    text = query.strip()
    if not text:
        raise ValueError("query is empty")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")

    company_key: str | None = None
    if company is not None:
        company_key = resolve_company_key(company)

    with Bm25Store(catalog_path) as store:
        if store.count_chunks() == 0:
            raise FileNotFoundError(
                f"No chunks in {catalog_path}. Run: filings-rag ingest"
            )
        hits = store.search_bm25(
            text,
            top_k=top_k,
            company_key=company_key,
            section_id=section_id,
        )

    return [
        RetrievedChunk(
            score=score,
            chunk_id=row["chunk_id"],
            company_key=row["company_key"],
            company_name=row["company_name"],
            accession_number=row["accession_number"],
            section_id=row["section_id"],
            item=row["item"],
            chunk_index=row["chunk_index"],
            text=row["text"],
            sec_url=row["sec_url"],
            fiscal_year=row["fiscal_year"],
        )
        for score, row in hits
    ]
