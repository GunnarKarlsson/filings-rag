"""BM25 retrieve on real filings."""

from pathlib import Path

import pytest

from filings_rag.config import FILINGS_10K_DIR
from filings_rag.ingest import ingest_filings
from filings_rag.retrieve.bm25 import retrieve_bm25
from filings_rag.store import Catalog

APPLE_NET_INCOME = "132,175"


@pytest.fixture(scope="module")
def catalog_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("bm25_retrieve") / "catalog.sqlite"
    for company in ("apple", "ibm"):
        if not any(FILINGS_10K_DIR.glob(f"{company}/*/10k.htm")):
            pytest.fail(
                "Download data with uv run python scripts/download_10k.py before running the tests"
            )
        ingest_filings(catalog_path=path, company=company, skip_embed=True)
    return path


def test_retrieve_bm25_finds_figure(catalog_path: Path) -> None:
    hits = retrieve_bm25(
        APPLE_NET_INCOME, company="apple", top_k=5, catalog_path=catalog_path
    )
    assert hits
    assert len(hits) <= 5
    assert all(APPLE_NET_INCOME in hit.text for hit in hits)
    assert all(hit.chunk_id and hit.accession_number and hit.sec_url for hit in hits)
    assert all(hit.company_name == "Apple" and hit.fiscal_year for hit in hits)
    assert hits[0].score >= hits[-1].score


def test_retrieve_bm25_filters_by_company_alias(catalog_path: Path) -> None:
    hits = retrieve_bm25("revenue", company="aapl", top_k=10, catalog_path=catalog_path)
    assert hits
    assert all(hit.company_key == "apple" for hit in hits)


def test_retrieve_bm25_filters_by_section(catalog_path: Path) -> None:
    hits = retrieve_bm25(
        "net income",
        company="apple",
        section_id="fs_income",
        top_k=3,
        catalog_path=catalog_path,
    )
    assert hits
    assert all(hit.section_id == "fs_income" for hit in hits)


def test_retrieve_bm25_without_filters_spans_companies(catalog_path: Path) -> None:
    hits = retrieve_bm25("revenue", top_k=500, catalog_path=catalog_path)
    assert {hit.company_key for hit in hits} == {"apple", "ibm"}


def test_retrieve_bm25_no_match_returns_empty(catalog_path: Path) -> None:
    assert retrieve_bm25("zzqxnotaword", catalog_path=catalog_path) == []


def test_retrieve_bm25_unknown_company(catalog_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown company"):
        retrieve_bm25("revenue", company="not_a_real_issuer_xyz", catalog_path=catalog_path)


def test_retrieve_bm25_rejects_bad_arguments(tmp_path: Path) -> None:
    path = tmp_path / "catalog.sqlite"
    with pytest.raises(ValueError, match="query is empty"):
        retrieve_bm25("  ", catalog_path=path)
    with pytest.raises(ValueError, match="top_k"):
        retrieve_bm25("revenue", top_k=0, catalog_path=path)


def test_retrieve_bm25_needs_ingested_chunks(tmp_path: Path) -> None:
    path = tmp_path / "catalog.sqlite"
    with pytest.raises(FileNotFoundError, match="filings-rag ingest"):
        retrieve_bm25("revenue", catalog_path=path)
    Catalog(path).close()
    with pytest.raises(FileNotFoundError, match="filings-rag ingest"):
        retrieve_bm25("revenue", catalog_path=path)
