"""Public retrieve entrypoint: dense and BM25 search, merged by rank."""

from dataclasses import replace
from enum import Enum
from pathlib import Path

from filings_rag.config import CATALOG_PATH, QDRANT_COLLECTION, QDRANT_PATH
from filings_rag.embed import TextEmbedder
from filings_rag.retrieve.blueprint_match import (
    match_blueprint_sections,
    merge_blueprint_and_general,
)
from filings_rag.retrieve.bm25 import retrieve_bm25
from filings_rag.retrieve.fuse import fuse_rrf
from filings_rag.retrieve.model import RetrievedChunk
from filings_rag.retrieve.companies import resolve_company_key
from filings_rag.retrieve.search import retrieve_dense
from filings_rag.store.catalog import Catalog
from filings_rag.store.qdrant import ChunkVectorStore


class RetrieveKind(Enum):
    """Which search finds the chunks."""

    DENSE = "dense"
    BM25 = "bm25"


def candidate_pool_size(top_k: int) -> int:
    """How many results each search returns before fusion."""
    return max(20, top_k * 4)


def search(
    kind: RetrieveKind,
    query: str,
    *,
    company: str | None = None,
    section_id: str | None = None,
    top_k: int = 5,
    catalog_path: Path = CATALOG_PATH,
    qdrant_path: Path = QDRANT_PATH,
    qdrant_collection: str = QDRANT_COLLECTION,
    embedder: TextEmbedder | None = None,
) -> list[RetrievedChunk]:
    """Run one search. Scores are cosine for DENSE and BM25 values for BM25."""
    match kind:
        case RetrieveKind.DENSE:
            return retrieve_dense(
                query,
                company=company,
                section_id=section_id,
                top_k=top_k,
                qdrant_path=qdrant_path,
                qdrant_collection=qdrant_collection,
                embedder=embedder,
            )
        case RetrieveKind.BM25:
            return retrieve_bm25(
                query,
                company=company,
                section_id=section_id,
                top_k=top_k,
                catalog_path=catalog_path,
            )


def _with_cosine_scores(
    query: str,
    hits: list[RetrievedChunk],
    *,
    qdrant_path: Path,
    qdrant_collection: str,
    embedder: TextEmbedder | None,
) -> list[RetrievedChunk]:
    """
    Replace BM25 scores with cosine scores, so every hit carries the score
    that ask compares with ASK_MIN_SCORE. A chunk with no stored vector gets 0.
    """
    if not hits:
        return hits
    if embedder is None:
        embedder = TextEmbedder()
    vector = embedder.embed_query(query.strip())
    with ChunkVectorStore(path=qdrant_path, collection=qdrant_collection) as store:
        scores = store.cosine_scores(vector, [hit.chunk_id for hit in hits])
    return [replace(hit, score=scores.get(hit.chunk_id, 0.0)) for hit in hits]


def retrieve(
    query: str,
    *,
    company: str | None = None,
    section_id: str | None = None,
    top_k: int = 5,
    catalog_path: Path = CATALOG_PATH,
    qdrant_path: Path = QDRANT_PATH,
    qdrant_collection: str = QDRANT_COLLECTION,
    embedder: TextEmbedder | None = None,
) -> list[RetrievedChunk]:
    """
    Run dense and BM25 search, fuse their rankings, and return the top_k chunks.

    Every returned score is a cosine similarity, whichever search found the chunk.
    When the question matches blueprint sections, those chunks are included first
    and the ordinary top_k retrieve results are appended after them.
    """
    if top_k < 1:
        raise ValueError("top_k must be >= 1")

    general = _hybrid_retrieve(
        query,
        company=company,
        section_id=section_id,
        top_k=top_k,
        catalog_path=catalog_path,
        qdrant_path=qdrant_path,
        qdrant_collection=qdrant_collection,
        embedder=embedder,
    )
    if section_id is not None:
        return general

    matched = match_blueprint_sections(query)
    if not matched:
        return general

    blueprint_hits: list[RetrievedChunk] = []
    for matched_section in matched:
        section_top_k = _section_chunk_count(
            catalog_path,
            company=company,
            section_id=matched_section,
        )
        if section_top_k < 1:
            continue
        blueprint_hits.extend(
            _hybrid_retrieve(
                query,
                company=company,
                section_id=matched_section,
                top_k=section_top_k,
                catalog_path=catalog_path,
                qdrant_path=qdrant_path,
                qdrant_collection=qdrant_collection,
                embedder=embedder,
            )
        )
    return merge_blueprint_and_general(blueprint_hits, general)


def _section_chunk_count(
    catalog_path: Path,
    *,
    company: str | None,
    section_id: str,
) -> int:
    company_key = resolve_company_key(company) if company is not None else None
    with Catalog(catalog_path) as catalog:
        return catalog.count_chunks(company_key=company_key, section_id=section_id)


def _hybrid_retrieve(
    query: str,
    *,
    company: str | None,
    section_id: str | None,
    top_k: int,
    catalog_path: Path,
    qdrant_path: Path,
    qdrant_collection: str,
    embedder: TextEmbedder | None,
) -> list[RetrievedChunk]:
    pool = candidate_pool_size(top_k)
    common = dict(
        company=company,
        section_id=section_id,
        top_k=pool,
        catalog_path=catalog_path,
        qdrant_path=qdrant_path,
        qdrant_collection=qdrant_collection,
        embedder=embedder,
    )
    dense_hits = search(RetrieveKind.DENSE, query, **common)
    bm25_hits = search(RetrieveKind.BM25, query, **common)

    by_id = {hit.chunk_id: hit for hit in bm25_hits}
    by_id.update({hit.chunk_id: hit for hit in dense_hits})
    fused_ids = fuse_rrf(
        [hit.chunk_id for hit in dense_hits],
        [hit.chunk_id for hit in bm25_hits],
        top_k=top_k,
    )
    fused = [by_id[chunk_id] for chunk_id in fused_ids]

    dense_ids = {hit.chunk_id for hit in dense_hits}
    missing = [hit for hit in fused if hit.chunk_id not in dense_ids]
    rescored = {
        hit.chunk_id: hit
        for hit in _with_cosine_scores(
            query,
            missing,
            qdrant_path=qdrant_path,
            qdrant_collection=qdrant_collection,
            embedder=embedder,
        )
    }
    return [rescored.get(hit.chunk_id, hit) for hit in fused]
