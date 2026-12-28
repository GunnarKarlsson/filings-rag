"""Local embedding model (BAAI/bge-small-en-v1.5 via sentence-transformers)."""

from __future__ import annotations

from pathlib import Path

from filings_rag.config import EMBEDDING_CACHE_DIR, EMBEDDING_DIM, EMBEDDING_MODEL

# bge-small-en-v1.5 retrieval instruction for queries (passages stay plain).
_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class TextEmbedder:
    """
    Embed passage or query text for storage / similarity search.

    Runs entirely in-process in this project's venv. Weights are cached under
    data/indexes/models/. Passages are embedded as-is; queries use the BGE
    instruction prefix.
    """

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL,
        *,
        cache_dir: Path = EMBEDDING_CACHE_DIR,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._model = None

    def _load(self):
        if self._model is None:
            from filings_rag.quiet import apply_quiet_logging

            apply_quiet_logging()
            from sentence_transformers import SentenceTransformer

            apply_quiet_logging()
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            # device="cpu": run on the machine CPU inside this venv (not a remote
            # service). Avoids flaky MPS/CUDA paths on laptops.
            self._model = SentenceTransformer(
                self.model_name,
                device="cpu",
                cache_folder=str(self.cache_dir),
            )
        return self._model

    @property
    def dim(self) -> int:
        return EMBEDDING_DIM

    def _encode(self, texts: list[str], *, batch_size: int) -> list[list[float]]:
        model = self._load()
        vectors = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        out = [list(map(float, row)) for row in vectors]
        if out and len(out[0]) != self.dim:
            raise ValueError(
                f"Expected {self.dim}-dim vectors from {self.model_name}, "
                f"got {len(out[0])}"
            )
        return out

    def embed_passages(self, texts: list[str], *, batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []
        return self._encode(texts, batch_size=batch_size)

    def embed_query(self, query: str) -> list[float]:
        text = query.strip()
        if not text:
            raise ValueError("query is empty")
        return self._encode([f"{_QUERY_PREFIX}{text}"], batch_size=1)[0]
