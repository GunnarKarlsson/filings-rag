"""FTS5 keyword index over catalog chunks, ranked with BM25.

Import this module directly. It is left out of store/__init__.py because
loading filings_rag.retrieve.lexical imports the retrieve package, which
imports the store package. For the same reason, the lexical helpers are
imported inside methods.
"""

import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import Self

from filings_rag.chunking.model import Chunk

# Only text is searchable, so a query word cannot match a company or section id.
_CREATE_TABLE = """
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(
    chunk_id UNINDEXED,
    company_key UNINDEXED,
    accession_number UNINDEXED,
    section_id UNINDEXED,
    text
)
"""

_INSERT = """
INSERT INTO chunk_fts (chunk_id, company_key, accession_number, section_id, text)
VALUES (?, ?, ?, ?, ?)
"""


class Bm25Store:
    """Keyword index kept in the same SQLite file as the catalog."""

    def __init__(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(
                f"No catalog at {path}. Run: filings-rag ingest"
            )
        self.path = path
        self._conn = sqlite3.connect(path)
        self._conn.row_factory = sqlite3.Row
        try:
            self._ensure_index()
        except Exception:
            self._conn.close()
            raise

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _ensure_index(self) -> None:
        """Build the index for older catalogs, or repair one an interrupted ingest left behind."""
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            self._conn.execute(_CREATE_TABLE)
            catalog_ids = {
                row[0] for row in self._conn.execute("SELECT chunk_id FROM chunk")
            }
            indexed_ids = [
                row[0] for row in self._conn.execute("SELECT chunk_id FROM chunk_fts")
            ]
            if len(indexed_ids) == len(catalog_ids) and set(indexed_ids) == catalog_ids:
                return
            self._conn.execute("DELETE FROM chunk_fts")
            rows = self._conn.execute(
                """
                SELECT chunk_id, company_key, accession_number, section_id, text
                FROM chunk
                """
            ).fetchall()
            self._insert(tuple(row) for row in rows)

    def _insert(self, rows: Iterable[tuple[str, str, str, str, str]]) -> None:
        # Imported here because filings_rag.retrieve loads this module.
        from filings_rag.retrieve.lexical import normalize_lexical_text

        self._conn.executemany(
            _INSERT,
            [
                (chunk_id, company_key, accession, section_id, normalize_lexical_text(text))
                for chunk_id, company_key, accession, section_id, text in rows
            ],
        )

    def replace_filing_chunks(
        self,
        *,
        company_key: str,
        accession_number: str,
        chunks: list[Chunk],
    ) -> None:
        """Idempotent write: drop prior rows for this filing, then insert."""
        with self._conn:
            self._conn.execute(
                "DELETE FROM chunk_fts WHERE company_key = ? AND accession_number = ?",
                (company_key, accession_number),
            )
            self._insert(
                (c.chunk_id, c.company_key, c.accession_number, c.section_id, c.text)
                for c in chunks
            )

    def count_chunks(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM chunk_fts").fetchone()[0])

    def search_bm25(
        self,
        query: str,
        *,
        company_key: str | None = None,
        section_id: str | None = None,
        top_k: int = 5,
    ) -> list[tuple[float, sqlite3.Row]]:
        """
        Keyword search for a raw user query.

        Returns (score, catalog chunk row) pairs, highest score first. The row
        holds the original chunk text.
        """
        # Imported here because filings_rag.retrieve loads this module.
        from filings_rag.retrieve.lexical import fts_match_query

        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        match = fts_match_query(query)
        if not match:
            return []

        clauses = ["chunk_fts MATCH ?"]
        params: list[object] = [match]
        if company_key:
            clauses.append("chunk_fts.company_key = ?")
            params.append(company_key)
        if section_id:
            clauses.append("chunk_fts.section_id = ?")
            params.append(section_id)
        params.append(top_k)

        # FTS5 reports better matches as more negative bm25() values.
        rows = self._conn.execute(
            f"""
            SELECT -bm25(chunk_fts) AS bm25_score, chunk.*
            FROM chunk_fts
            JOIN chunk ON chunk.chunk_id = chunk_fts.chunk_id
            WHERE {' AND '.join(clauses)}
            ORDER BY bm25_score DESC, chunk.chunk_id
            LIMIT ?
            """,
            params,
        ).fetchall()
        return [(float(row["bm25_score"]), row) for row in rows]
