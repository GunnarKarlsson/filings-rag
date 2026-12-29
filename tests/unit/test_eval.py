"""Golden eval loading and scoring helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from filings_rag.blueprint.io import load_blueprint
from filings_rag.config import BLUEPRINT_PATH, FILINGS_10K_DIR, GOLDEN_PATH
from filings_rag.eval import (
    citation_present,
    load_golden,
    retrieval_hit,
    summarize,
)
from filings_rag.eval.model import GoldenItem, ItemScore
from filings_rag.generate.model import AnswerSupport, AskResult, Citation
from filings_rag.parse import list_filing_paths, parse_filing
from filings_rag.retrieve.companies import resolve_company_key
from filings_rag.retrieve.model import RetrievedChunk


def _chunk(
    *,
    company_key: str = "apple",
    section_id: str = "fs_income",
    text: str = "Net income $ 132,175",
) -> RetrievedChunk:
    return RetrievedChunk(
        score=0.8,
        chunk_id=f"{company_key}:acc:{section_id}:0",
        company_key=company_key,
        company_name=company_key.title(),
        accession_number="acc",
        section_id=section_id,
        item="8",
        chunk_index=0,
        text=text,
        sec_url="https://www.sec.gov/example.htm",
        fiscal_year=2026,
    )


def test_golden_file_loads() -> None:
    items = load_golden(GOLDEN_PATH)
    assert len(items) >= 18
    ids = {item.id for item in items}
    companies = {item.company for item in items}
    assert "apple-net-income" in ids
    assert "nvidia-data-center" in ids
    assert "microsoft-ai-risk" in ids
    assert "oracle-net-income" in ids
    assert "tesla-revenue" in ids
    assert "intel-foundry-risk" in ids
    assert "salesforce-agentforce-risk" in ids
    assert "netflix-revenue" in ids
    assert {"tesla", "intel", "salesforce", "amd", "netflix"} <= companies


def test_golden_needles_are_in_real_filings() -> None:
    items = load_golden(GOLDEN_PATH)
    blueprint = load_blueprint(BLUEPRINT_PATH)
    paths = {p.parts[-3]: p for p in list_filing_paths(FILINGS_10K_DIR)}
    if not paths:
        pytest.fail("Need local 10-Ks; run ./scripts/download_10k.sh")

    parsed_cache: dict[str, str] = {}
    for item in items:
        key = resolve_company_key(item.company)
        if key not in paths:
            pytest.fail(f"No local filing for {item.company}")
        if key not in parsed_cache:
            parsed = parse_filing(paths[key], blueprint)
            parsed_cache[key] = "\n".join(section.text for section in parsed.sections)
        blob = parsed_cache[key]
        for needle in item.must_contain:
            assert needle in blob, f"{item.id}: {needle!r} not in {key} filing text"


def test_retrieval_hit_requires_company_section_and_text() -> None:
    item = GoldenItem(
        id="apple-net-income",
        question="net income",
        company="apple",
        expected_section_ids=("fs_income", "item_8"),
        must_contain=("132,175",),
    )
    assert retrieval_hit(item, [_chunk()])
    assert retrieval_hit(item, [_chunk(section_id="item_9a")])
    assert not retrieval_hit(item, [])
    assert not retrieval_hit(item, [_chunk(company_key="nvidia")])
    assert not retrieval_hit(item, [_chunk(text="Net income was higher.")])

    section_only = GoldenItem(
        id="section-only",
        question="risk factors",
        company="apple",
        expected_section_ids=("item_1a",),
        must_contain=(),
    )
    assert retrieval_hit(section_only, [_chunk(section_id="item_1a", text="Risks.")])
    assert not retrieval_hit(section_only, [_chunk()])


def test_citation_present_requires_retrieved_ids() -> None:
    hit = _chunk()
    citation = Citation(
        citation_id=1,
        chunk_id=hit.chunk_id,
        company_key=hit.company_key,
        company_name=hit.company_name,
        section_id=hit.section_id,
        item=hit.item,
        chunk_index=hit.chunk_index,
        sec_url=hit.sec_url,
        fiscal_year=hit.fiscal_year,
        score=hit.score,
    )
    grounded = AskResult(
        question="q",
        answer="132,175 [1]",
        support=AnswerSupport.GROUNDED,
        citations=(citation,),
        retrieved=(hit,),
        company_key="apple",
        model="fake",
    )
    empty = AskResult(
        question="q",
        answer="no cite",
        support=AnswerSupport.WEAK_EVIDENCE,
        citations=(),
        retrieved=(hit,),
        company_key="apple",
        model="fake",
    )
    stray = AskResult(
        question="q",
        answer="x [1]",
        support=AnswerSupport.GROUNDED,
        citations=(
            Citation(
                citation_id=1,
                chunk_id="not-retrieved",
                company_key="apple",
                company_name="Apple",
                section_id="fs_income",
                item="8",
                chunk_index=0,
                sec_url=hit.sec_url,
                fiscal_year=2026,
                score=0.8,
            ),
        ),
        retrieved=(hit,),
        company_key="apple",
        model="fake",
    )
    assert citation_present(grounded)
    assert not citation_present(empty)
    assert not citation_present(stray)


def test_summarize_rates() -> None:
    report = summarize(
        [
            ItemScore("a", True, True, ("fs_income",)),
            ItemScore("b", False, False, ("item_1",)),
        ]
    )
    assert report.retrieval_hit_rate == 0.5
    assert report.citation_presence_rate == 0.5

    skipped = summarize([ItemScore("a", True, None, ("fs_income",))])
    assert skipped.citation_presence_rate is None


def test_load_golden_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_golden(tmp_path / "missing.jsonl")
