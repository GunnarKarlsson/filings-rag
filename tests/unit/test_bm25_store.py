"""FTS5 BM25 index in the SQLite catalog, on real filings."""

from __future__ import annotations

import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from filings_rag.config import FILINGS_10K_DIR
from filings_rag.ingest import ingest_filings
from filings_rag.store import Catalog
from filings_rag.store.bm25 import Bm25Store

NVIDIA_REVENUE = "215,938"


def _catalog_chunk_count(path: Path) -> int:
    with Catalog(path) as catalog:
        return catalog.stats().chunks


def _indexed_ids(path: Path) -> list[str]:
    """Read the index directly, because opening Bm25Store would repair it."""
    with closing(sqlite3.connect(path)) as conn:
        return [row[0] for row in conn.execute("SELECT chunk_id FROM chunk_fts")]


def _execute(path: Path, sql: str) -> None:
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(sql)


@pytest.fixture(scope="module")
def shared_catalog(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("bm25") / "catalog.sqlite"
    for company in ("nvidia", "ibm"):
        if not any(FILINGS_10K_DIR.glob(f"{company}/*/10k.htm")):
            pytest.fail(
                "Download data with uv run python scripts/download_10k.py before running the tests"
            )
        ingest_filings(catalog_path=path, company=company, skip_embed=True)
    return path


@pytest.fixture()
def catalog_copy(shared_catalog: Path, tmp_path: Path) -> Path:
    path = tmp_path / "catalog.sqlite"
    shutil.copy(shared_catalog, path)
    return path


def test_ingest_indexes_every_chunk(shared_catalog: Path) -> None:
    ids = _indexed_ids(shared_catalog)
    assert ids
    assert len(ids) == _catalog_chunk_count(shared_catalog)


def test_figure_search_returns_original_nvidia_text(shared_catalog: Path) -> None:
    with Bm25Store(shared_catalog) as store:
        hits = store.search_bm25(NVIDIA_REVENUE)
    assert hits
    assert all(row["company_key"] == "nvidia" for _, row in hits)
    assert all(NVIDIA_REVENUE in row["text"] for _, row in hits)
    assert any("Revenue" in row["text"] for _, row in hits)


def test_results_are_ranked_and_limited(shared_catalog: Path) -> None:
    with Bm25Store(shared_catalog) as store:
        hits = store.search_bm25("revenue growth", top_k=5)
    scores = [score for score, _ in hits]
    assert len(scores) == 5
    assert scores == sorted(scores, reverse=True)
    assert scores[-1] > 0


def test_company_filter_stays_inside_company(shared_catalog: Path) -> None:
    with Bm25Store(shared_catalog) as store:
        for company in ("nvidia", "ibm"):
            hits = store.search_bm25("revenue", company_key=company, top_k=20)
            assert hits
            assert all(row["company_key"] == company for _, row in hits)
        assert store.search_bm25(NVIDIA_REVENUE, company_key="ibm") == []


def test_section_filter_stays_inside_section(shared_catalog: Path) -> None:
    with Bm25Store(shared_catalog) as store:
        hits = store.search_bm25("revenue", company_key="nvidia", section_id="fs_income")
    assert hits
    assert all(row["section_id"] == "fs_income" for _, row in hits)


def test_query_without_terms_returns_nothing(shared_catalog: Path) -> None:
    with Bm25Store(shared_catalog) as store:
        assert store.search_bm25("?!") == []


def test_reingest_does_not_duplicate_rows(catalog_copy: Path) -> None:
    before = sorted(_indexed_ids(catalog_copy))
    ingest_filings(catalog_path=catalog_copy, company="ibm", skip_embed=True)
    assert sorted(_indexed_ids(catalog_copy)) == before


def test_replace_drops_stale_rows_for_that_filing(catalog_copy: Path) -> None:
    with Bm25Store(catalog_copy) as store:
        (_, row), *_ = store.search_bm25("revenue", company_key="ibm", top_k=1)
        accession = row["accession_number"]
        with closing(sqlite3.connect(catalog_copy)) as conn, conn:
            conn.execute(
                """
                INSERT INTO chunk_fts
                    (chunk_id, company_key, accession_number, section_id, text)
                VALUES ('stale', 'ibm', ?, 'item_1', 'stale')
                """,
                (accession,),
            )
        store.replace_filing_chunks(
            company_key="ibm", accession_number=accession, chunks=[]
        )
        assert store.search_bm25("revenue", company_key="ibm") == []
        assert store.search_bm25(NVIDIA_REVENUE, company_key="nvidia")
    assert "stale" not in _indexed_ids(catalog_copy)


def test_open_builds_index_for_older_catalog(catalog_copy: Path) -> None:
    _execute(catalog_copy, "DROP TABLE chunk_fts")
    with Bm25Store(catalog_copy) as store:
        assert store.count_chunks() == _catalog_chunk_count(catalog_copy)
        assert store.search_bm25(NVIDIA_REVENUE, company_key="nvidia")


def test_open_repairs_partial_index(catalog_copy: Path) -> None:
    _execute(catalog_copy, "DELETE FROM chunk_fts WHERE company_key = 'nvidia'")
    with Bm25Store(catalog_copy) as store:
        assert store.count_chunks() == _catalog_chunk_count(catalog_copy)


def test_missing_catalog_is_not_created(tmp_path: Path) -> None:
    path = tmp_path / "missing.sqlite"
    with pytest.raises(FileNotFoundError):
        Bm25Store(path)
    assert not path.exists()
