"""Parse → chunk → SQLite catalog → optional local embed + Qdrant."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from filings_rag.blueprint.io import load_blueprint
from filings_rag.blueprint.model import Blueprint
from filings_rag.chunking import chunks_for_filing
from filings_rag.config import (
    BLUEPRINT_PATH,
    CATALOG_PATH,
    FILINGS_10K_DIR,
    QDRANT_COLLECTION,
    QDRANT_PATH,
)
from filings_rag.embed import TextEmbedder
from filings_rag.parse import list_filing_paths, parse_filing
from filings_rag.store import Catalog
from filings_rag.store.bm25 import Bm25Store
from filings_rag.store.qdrant import ChunkVectorStore


@dataclass(frozen=True)
class IngestResult:
    mode: str
    filing_count: int
    chunk_count: int
    catalog_path: Path
    vector_count: int | None = None
    qdrant_location: str | None = None


def _source_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ingest_filings(
    *,
    filings_dir: Path = FILINGS_10K_DIR,
    blueprint_path: Path = BLUEPRINT_PATH,
    catalog_path: Path = CATALOG_PATH,
    company: str | None = None,
    skip_embed: bool = False,
    qdrant_path: Path | None = QDRANT_PATH,
    qdrant_collection: str = QDRANT_COLLECTION,
    embedder: TextEmbedder | None = None,
) -> IngestResult:
    if not blueprint_path.is_file():
        raise FileNotFoundError(f"Missing blueprint: {blueprint_path}")

    blueprint: Blueprint = load_blueprint(blueprint_path)
    paths = list_filing_paths(filings_dir)
    if company:
        paths = [p for p in paths if p.parts[-3] == company]
    if not paths:
        raise FileNotFoundError(f"No 10-K HTML under {filings_dir}")

    vectors: ChunkVectorStore | None = None
    if not skip_embed:
        vectors = ChunkVectorStore(
            path=qdrant_path,
            collection=qdrant_collection,
        )
        health = vectors.health()
        if not health.reachable:
            vectors.close()
            raise ConnectionError(
                f"Local Qdrant store not usable at {qdrant_path}: {health.detail}"
            )
        vectors.ensure_collection()
        if embedder is None:
            embedder = TextEmbedder()

    started = datetime.now(timezone.utc).isoformat()
    total_chunks = 0
    total_vectors = 0
    mode = "skip_embed" if skip_embed else "embed"

    try:
        with Catalog(catalog_path) as catalog, Bm25Store(catalog_path) as keywords:
            for path in paths:
                parsed = parse_filing(path, blueprint)
                chunks = chunks_for_filing(parsed, blueprint)
                if not chunks:
                    continue
                first = chunks[0]
                catalog.replace_filing_chunks(
                    company_key=first.company_key,
                    accession_number=first.accession_number,
                    cik=first.cik,
                    company_name=first.company_name,
                    form=first.form,
                    fiscal_year=first.fiscal_year,
                    sec_url=first.sec_url,
                    path=str(path),
                    source_hash=_source_hash(path),
                    chunks=chunks,
                )
                keywords.replace_filing_chunks(
                    company_key=first.company_key,
                    accession_number=first.accession_number,
                    chunks=chunks,
                )
                total_chunks += len(chunks)

                if vectors is not None and embedder is not None:
                    vecs = embedder.embed_passages([c.text for c in chunks])
                    total_vectors += vectors.upsert_chunks(chunks, vecs)

            catalog.record_run(
                mode=mode,
                filing_count=len(paths),
                chunk_count=total_chunks,
                started_at=started,
            )
    finally:
        if vectors is not None:
            vectors.close()

    return IngestResult(
        mode=mode,
        filing_count=len(paths),
        chunk_count=total_chunks,
        catalog_path=catalog_path,
        vector_count=None if skip_embed else total_vectors,
        qdrant_location=None if skip_embed else str(qdrant_path),
    )
