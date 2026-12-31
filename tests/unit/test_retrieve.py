"""Company resolve + dense retrieve tests (real local filings / indexes)."""

from __future__ import annotations

from pathlib import Path

import pytest

from filings_rag.config import (
    CATALOG_PATH,
    EMBEDDING_CACHE_DIR,
    EMBEDDING_DIM,
    FILINGS_10K_DIR,
    QDRANT_PATH,
)
from filings_rag.embed import TextEmbedder
from filings_rag.ingest import ingest_filings
from filings_rag.retrieve import (
    RetrieveKind,
    list_company_keys,
    resolve_company_key,
    retrieve,
    search,
)
from filings_rag.store.qdrant import ChunkVectorStore


def test_list_company_keys_from_corpus() -> None:
    keys = list_company_keys(FILINGS_10K_DIR)
    if not keys:
        pytest.fail(
            "Download data with uv run python scripts/download_10k.py before running the tests"
        )
    assert "apple" in keys
    assert "nvidia" in keys


def test_resolve_company_key_aliases() -> None:
    assert resolve_company_key("apple") == "apple"
    assert resolve_company_key("Apple") == "apple"
    assert resolve_company_key("AAPL") == "apple"
    assert resolve_company_key("google") == "google_alphabet"
    assert resolve_company_key("msft") == "microsoft"


def test_resolve_company_key_unknown() -> None:
    with pytest.raises(ValueError, match="Unknown company"):
        resolve_company_key("not_a_real_issuer_xyz")


def test_embed_query_dimension() -> None:
    vector = TextEmbedder(cache_dir=EMBEDDING_CACHE_DIR).embed_query("net income")
    assert len(vector) == EMBEDDING_DIM


def test_retrieve_filtered_by_company(tmp_path: Path) -> None:
    catalog = tmp_path / "catalog.sqlite"
    qpath = tmp_path / "qdrant"
    collection = "filings_chunks_retrieve_test"
    ingest_filings(
        catalog_path=catalog,
        company="apple",
        skip_embed=False,
        qdrant_path=qpath,
        qdrant_collection=collection,
    )

    hits = retrieve(
        "net income",
        company="apple",
        top_k=5,
        qdrant_path=qpath,
        qdrant_collection=collection,
        catalog_path=catalog,
        embedder=TextEmbedder(cache_dir=EMBEDDING_CACHE_DIR),
    )
    assert hits
    assert any(h.section_id == "fs_income" for h in hits)
    assert any(h.section_id != "fs_income" for h in hits)
    assert all(h.company_key == "apple" for h in hits)
    assert all(h.text for h in hits)
    # Fused order follows ranks, so cosine scores need not descend.
    assert all(0.0 < h.score <= 1.0 for h in hits)

    # Section filter should only return that section when present.
    sectioned = retrieve(
        "revenue",
        company="aapl",
        section_id="fs_income",
        top_k=3,
        qdrant_path=qpath,
        qdrant_collection=collection,
        catalog_path=catalog,
        embedder=TextEmbedder(cache_dir=EMBEDDING_CACHE_DIR),
    )
    assert sectioned
    assert all(h.section_id == "fs_income" for h in sectioned)


def test_hybrid_retrieve_finds_figure_with_cosine_scores(tmp_path: Path) -> None:
    catalog = tmp_path / "catalog.sqlite"
    qpath = tmp_path / "qdrant"
    collection = "filings_chunks_hybrid_test"
    ingest_filings(
        catalog_path=catalog,
        company="apple",
        skip_embed=False,
        qdrant_path=qpath,
        qdrant_collection=collection,
    )
    common = dict(
        company="apple",
        top_k=5,
        qdrant_path=qpath,
        qdrant_collection=collection,
        catalog_path=catalog,
        embedder=TextEmbedder(cache_dir=EMBEDDING_CACHE_DIR),
    )

    hits = retrieve("132,175", **common)
    assert hits
    assert any("132,175" in h.text for h in hits)
    assert all(h.company_key == "apple" for h in hits)
    assert all(0.0 < h.score <= 1.0 for h in hits)

    dense = search(RetrieveKind.DENSE, "132,175", **common)
    assert dense[0].score >= dense[-1].score

    bm25 = search(RetrieveKind.BM25, "132,175", **common)
    assert bm25
    assert all("132,175" in h.text for h in bm25)
    assert bm25[0].score > 1.0


def test_income_retrieve_includes_fs_income_and_general_chunks() -> None:
    if not QDRANT_PATH.exists() or not CATALOG_PATH.exists():
        pytest.fail("Need indexed vectors; run filings-rag ingest")
    embedder = TextEmbedder(cache_dir=EMBEDDING_CACHE_DIR)
    for company, question, needle in (
        ("apple", "What net income did Apple report?", "132,175"),
        ("microsoft", "What net income did Microsoft report?", "133,749"),
        ("microsoft", "What total revenue did Microsoft report?", "331,839"),
        ("apple", "What profit did Apple report?", "132,175"),
        ("microsoft", "What profit did Microsoft report?", "133,749"),
        ("apple", "Did Apple lose money in 2025", "112,010"),
        ("apple", "Did Apple's earnings increase year on year?", "132,175"),
    ):
        hits = retrieve(
            question,
            company=company,
            top_k=5,
            embedder=embedder,
        )
        assert hits[0].section_id == "fs_income"
        assert any(hit.section_id == "fs_income" and needle in hit.text for hit in hits)
        assert any(hit.section_id != "fs_income" for hit in hits)


def test_beyond_income_keeps_general_retrieve_chunks() -> None:
    if not QDRANT_PATH.exists() or not CATALOG_PATH.exists():
        pytest.fail("Need indexed vectors; run filings-rag ingest")
    hits = retrieve(
        "beyond income what stands out for apple?",
        company="apple",
        top_k=5,
        embedder=TextEmbedder(cache_dir=EMBEDDING_CACHE_DIR),
    )
    assert any(hit.section_id == "fs_income" for hit in hits)
    assert any(hit.section_id != "fs_income" for hit in hits)
    assert len(hits) > 5


def test_qdrant_search_empty_filter_still_works(tmp_path: Path) -> None:
    catalog = tmp_path / "catalog.sqlite"
    qpath = tmp_path / "qdrant"
    collection = "filings_chunks_search_test"
    ingest_filings(
        catalog_path=catalog,
        company="nvidia",
        skip_embed=False,
        qdrant_path=qpath,
        qdrant_collection=collection,
    )
    embedder = TextEmbedder(cache_dir=EMBEDDING_CACHE_DIR)
    vector = embedder.embed_query("data center revenue")
    with ChunkVectorStore(path=qpath, collection=collection) as store:
        hits = store.search(vector, top_k=3)
    assert len(hits) == 3
    assert hits[0][0] >= hits[-1][0]
