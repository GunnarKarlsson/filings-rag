"""Dense retrieve over the local Qdrant chunk store (no LLM)."""

from __future__ import annotations

from pathlib import Path

from filings_rag.config import QDRANT_COLLECTION, QDRANT_PATH
from filings_rag.embed import TextEmbedder
from filings_rag.retrieve.companies import resolve_company_key
from filings_rag.retrieve.model import RetrievedChunk
from filings_rag.store.qdrant import ChunkVectorStore


def retrieve_dense(
    query: str,
    *,
    company: str | None = None,
    section_id: str | None = None,
    top_k: int = 5,
    qdrant_path: Path = QDRANT_PATH,
    qdrant_collection: str = QDRANT_COLLECTION,
    embedder: TextEmbedder | None = None,
) -> list[RetrievedChunk]:
    """
    Embed the query and return the top matching chunks from Qdrant.

    When company is set, resolve it to a company_key and filter search.
    Each score is a cosine similarity, higher is better.
    """
    text = query.strip()
    if not text:
        raise ValueError("query is empty")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")

    company_key: str | None = None
    if company is not None:
        company_key = resolve_company_key(company)

    if embedder is None:
        embedder = TextEmbedder()
    vector = embedder.embed_query(text)

    with ChunkVectorStore(path=qdrant_path, collection=qdrant_collection) as store:
        health = store.health()
        if not health.reachable:
            raise ConnectionError(
                f"Local Qdrant store not usable at {qdrant_path}: {health.detail}"
            )
        if health.points == 0:
            raise FileNotFoundError(
                f"No vectors in {qdrant_path}. Run: filings-rag ingest"
            )
        hits = store.search(
            vector,
            top_k=top_k,
            company_key=company_key,
            section_id=section_id,
        )

    results: list[RetrievedChunk] = []
    for score, payload in hits:
        fiscal = payload.get("fiscal_year")
        results.append(
            RetrievedChunk(
                score=score,
                chunk_id=str(payload.get("chunk_id", "")),
                company_key=str(payload.get("company_key", "")),
                company_name=str(payload.get("company_name", "")),
                accession_number=str(payload.get("accession_number", "")),
                section_id=str(payload.get("section_id", "")),
                item=str(payload.get("item", "")),
                chunk_index=int(payload.get("chunk_index") or 0),
                text=str(payload.get("text", "")),
                sec_url=str(payload.get("sec_url", "")),
                fiscal_year=int(fiscal) if fiscal is not None else None,
            )
        )
    return results
