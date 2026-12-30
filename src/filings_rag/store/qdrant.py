"""Qdrant collection for chunk vectors (local on-disk by default)."""

from __future__ import annotations

import math
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from filings_rag.chunking.model import Chunk
from filings_rag.config import (
    EMBEDDING_DIM,
    QDRANT_COLLECTION,
    QDRANT_PATH,
)


def point_id_for_chunk(chunk_id: str) -> str:
    """Stable UUID string derived from the catalog chunk_id."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


@dataclass(frozen=True)
class QdrantStats:
    location: str
    collection: str
    reachable: bool
    points: int | None
    detail: str | None = None


class ChunkVectorStore:
    """
    Vector store for chunks.

    Uses embedded Qdrant writing under data/indexes/qdrant/.
    """

    def __init__(
        self,
        *,
        path: Path = QDRANT_PATH,
        collection: str = QDRANT_COLLECTION,
        vector_size: int = EMBEDDING_DIM,
    ) -> None:
        from qdrant_client import QdrantClient

        self.collection = collection
        self.vector_size = vector_size
        self.path = path
        path.mkdir(parents=True, exist_ok=True)
        self.location = str(path)
        self._client = QdrantClient(path=str(path))

    def close(self) -> None:
        close = getattr(self._client, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> ChunkVectorStore:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def ensure_collection(self) -> None:
        from qdrant_client.http import models as qm

        names = {c.name for c in self._client.get_collections().collections}
        if self.collection in names:
            return
        self._client.create_collection(
            collection_name=self.collection,
            vectors_config=qm.VectorParams(
                size=self.vector_size,
                distance=qm.Distance.COSINE,
            ),
        )

    def delete_collection(self) -> None:
        names = {c.name for c in self._client.get_collections().collections}
        if self.collection in names:
            self._client.delete_collection(self.collection)

    def delete_filing(self, company_key: str, accession_number: str) -> None:
        from qdrant_client.http import models as qm

        self.ensure_collection()
        self._client.delete(
            collection_name=self.collection,
            points_selector=qm.FilterSelector(
                filter=qm.Filter(
                    must=[
                        qm.FieldCondition(
                            key="company_key",
                            match=qm.MatchValue(value=company_key),
                        ),
                        qm.FieldCondition(
                            key="accession_number",
                            match=qm.MatchValue(value=accession_number),
                        ),
                    ]
                )
            ),
        )

    def upsert_chunks(
        self,
        chunks: list[Chunk],
        vectors: list[list[float]],
    ) -> int:
        from qdrant_client.http import models as qm

        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors length mismatch")
        if not chunks:
            return 0
        self.ensure_collection()
        # Replace this filing's vectors so re-ingest stays idempotent.
        self.delete_filing(chunks[0].company_key, chunks[0].accession_number)
        points = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            payload: dict[str, Any] = {
                "chunk_id": chunk.chunk_id,
                "company_key": chunk.company_key,
                "accession_number": chunk.accession_number,
                "cik": chunk.cik,
                "company_name": chunk.company_name,
                "form": chunk.form,
                "fiscal_year": chunk.fiscal_year,
                "sec_url": chunk.sec_url,
                "section_id": chunk.section_id,
                "item": chunk.item,
                "chunk_index": chunk.chunk_index,
                "content_hash": chunk.content_hash,
                "text": chunk.text,
            }
            points.append(
                qm.PointStruct(
                    id=point_id_for_chunk(chunk.chunk_id),
                    vector=vector,
                    payload=payload,
                )
            )
        self._client.upsert(collection_name=self.collection, points=points)
        return len(points)

    def count_points(self) -> int:
        self.ensure_collection()
        result = self._client.count(collection_name=self.collection, exact=True)
        return int(result.count)

    def search(
        self,
        query_vector: list[float],
        *,
        top_k: int = 5,
        company_key: str | None = None,
        section_id: str | None = None,
    ) -> list[tuple[float, dict[str, Any]]]:
        """
        Dense search. Returns (score, payload) pairs, highest score first.
        """
        from qdrant_client.http import models as qm

        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        self.ensure_collection()

        must: list[qm.FieldCondition] = []
        if company_key:
            must.append(
                qm.FieldCondition(
                    key="company_key",
                    match=qm.MatchValue(value=company_key),
                )
            )
        if section_id:
            must.append(
                qm.FieldCondition(
                    key="section_id",
                    match=qm.MatchValue(value=section_id),
                )
            )
        query_filter = qm.Filter(must=must) if must else None

        # qdrant-client 1.20+: query_points; fall back to search if needed.
        if hasattr(self._client, "query_points"):
            response = self._client.query_points(
                collection_name=self.collection,
                query=query_vector,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )
            hits = response.points
        else:
            hits = self._client.search(
                collection_name=self.collection,
                query_vector=query_vector,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )

        out: list[tuple[float, dict[str, Any]]] = []
        for hit in hits:
            payload = dict(hit.payload or {})
            score = float(hit.score) if hit.score is not None else 0.0
            out.append((score, payload))
        return out

    def cosine_scores(
        self,
        query_vector: list[float],
        chunk_ids: list[str],
    ) -> dict[str, float]:
        """
        Cosine similarity between the query and each stored chunk vector.

        Chunks with no stored vector are left out of the result.
        """
        if not chunk_ids:
            return {}
        self.ensure_collection()
        id_by_point = {point_id_for_chunk(chunk_id): chunk_id for chunk_id in chunk_ids}
        records = self._client.retrieve(
            collection_name=self.collection,
            ids=list(id_by_point),
            with_vectors=True,
            with_payload=False,
        )
        query_norm = math.sqrt(sum(x * x for x in query_vector))
        scores: dict[str, float] = {}
        for record in records:
            vector = record.vector
            if not isinstance(vector, list) or query_norm == 0:
                continue
            norm = math.sqrt(sum(x * x for x in vector))
            if norm == 0:
                continue
            dot = sum(x * y for x, y in zip(query_vector, vector, strict=True))
            scores[id_by_point[str(record.id)]] = dot / (query_norm * norm)
        return scores

    def health(self) -> QdrantStats:
        try:
            self._client.get_collections()
            names = {c.name for c in self._client.get_collections().collections}
            if self.collection not in names:
                return QdrantStats(
                    location=self.location,
                    collection=self.collection,
                    reachable=True,
                    points=0,
                    detail="collection not created yet",
                )
            return QdrantStats(
                location=self.location,
                collection=self.collection,
                reachable=True,
                points=self.count_points(),
            )
        except Exception as exc:  # noqa: BLE001 — surface failures to status
            return QdrantStats(
                location=self.location,
                collection=self.collection,
                reachable=False,
                points=None,
                detail=str(exc),
            )


def clear_vector_store(path: Path = QDRANT_PATH) -> bool:
    """Remove the on-disk embedded Qdrant directory. Returns True if something was deleted."""
    if path.exists():
        shutil.rmtree(path)
        return True
    return False
