"""Local embedding model smoke tests."""

from __future__ import annotations

from filings_rag.config import EMBEDDING_CACHE_DIR, EMBEDDING_DIM, EMBEDDING_MODEL
from filings_rag.embed import TextEmbedder


def test_embed_passages_returns_normalized_vectors() -> None:
    embedder = TextEmbedder(model_name=EMBEDDING_MODEL, cache_dir=EMBEDDING_CACHE_DIR)
    vectors = embedder.embed_passages(
        [
            "Revenue increased year over year.",
            "Interest income was higher in fiscal 2026.",
        ]
    )
    assert len(vectors) == 2
    assert all(len(v) == EMBEDDING_DIM for v in vectors)
    # normalize_embeddings=True → unit-ish length
    for v in vectors:
        norm_sq = sum(x * x for x in v)
        assert 0.99 <= norm_sq <= 1.01


def test_embed_empty_list() -> None:
    assert TextEmbedder().embed_passages([]) == []
