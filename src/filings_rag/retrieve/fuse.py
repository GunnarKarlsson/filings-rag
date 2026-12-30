"""Merge dense and BM25 rankings with Reciprocal Rank Fusion (RRF)."""

from collections.abc import Sequence

RRF_K = 60


def _ranks(chunk_ids: Sequence[str]) -> dict[str, int]:
    """Map each chunk id to its 1-based rank, keeping the first occurrence."""
    return {chunk_id: rank for rank, chunk_id in enumerate(dict.fromkeys(chunk_ids), 1)}


def _contribution(rank: int | None) -> float:
    return 0.0 if rank is None else 1.0 / (RRF_K + rank)


def fuse_rrf(
    dense_ids: Sequence[str],
    bm25_ids: Sequence[str],
    *,
    top_k: int,
) -> list[str]:
    """
    Return the top_k chunk ids after fusing two best-first rankings.

    Only ranks count, so the two searches' scores never need comparing.
    Ties go to the better dense rank, then to the lower chunk id.
    """
    if top_k < 1:
        raise ValueError("top_k must be >= 1")

    dense = _ranks(dense_ids)
    bm25 = _ranks(bm25_ids)

    def order(chunk_id: str) -> tuple[float, float, str]:
        dense_rank = dense.get(chunk_id)
        score = _contribution(dense_rank) + _contribution(bm25.get(chunk_id))
        return (-score, float("inf") if dense_rank is None else dense_rank, chunk_id)

    return sorted(dense.keys() | bm25.keys(), key=order)[:top_k]
