"""Local on-disk Qdrant upsert / ingest smoke tests (no Docker)."""

from __future__ import annotations

from pathlib import Path

import pytest

from filings_rag.blueprint.io import load_blueprint
from filings_rag.chunking import chunks_for_filing
from filings_rag.config import BLUEPRINT_PATH, EMBEDDING_CACHE_DIR, FILINGS_10K_DIR
from filings_rag.embed import TextEmbedder
from filings_rag.ingest import ingest_filings
from filings_rag.parse import parse_filing
from filings_rag.store.qdrant import ChunkVectorStore


def test_upsert_nvidia_chunks(tmp_path: Path) -> None:
    path = next(FILINGS_10K_DIR.glob("nvidia/*/10k.htm"), None)
    if path is None:
        pytest.fail(
            "Download data with uv run python scripts/download_10k.py before running the tests"
        )

    blueprint = load_blueprint(BLUEPRINT_PATH)
    parsed = parse_filing(path, blueprint)
    chunks = chunks_for_filing(parsed, blueprint)
    sample = [c for c in chunks if c.section_id == "fs_income"][:2] or chunks[:2]
    assert sample

    qpath = tmp_path / "qdrant"
    with ChunkVectorStore(path=qpath, collection="filings_chunks_test") as store:
        vectors = TextEmbedder(cache_dir=EMBEDDING_CACHE_DIR).embed_passages(
            [c.text for c in sample]
        )
        n = store.upsert_chunks(sample, vectors)
        assert n == len(sample)
        assert store.count_points() == len(sample)

        n2 = store.upsert_chunks(sample, vectors)
        assert n2 == len(sample)
        assert store.count_points() == len(sample)


def test_ingest_embed_one_company(tmp_path: Path) -> None:
    catalog = tmp_path / "catalog.sqlite"
    qpath = tmp_path / "qdrant"
    result = ingest_filings(
        catalog_path=catalog,
        company="nvidia",
        skip_embed=False,
        qdrant_path=qpath,
        qdrant_collection="filings_chunks_ingest_test",
    )
    assert result.mode == "embed"
    assert result.chunk_count > 0
    assert result.vector_count == result.chunk_count

    with ChunkVectorStore(
        path=qpath, collection="filings_chunks_ingest_test"
    ) as store:
        assert store.count_points() == result.chunk_count
