"""Golden eval loading and scoring helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from filings_rag.blueprint.io import load_blueprint
from filings_rag.config import BLUEPRINT_PATH, FILINGS_10K_DIR, GOLDEN_PATH
from filings_rag.eval import (
    answer_matches,
    citation_present,
    compare_retrieval_hit,
    load_golden,
    refuse_correct,
    retrieval_hit,
    summarize,
)
from filings_rag.eval.model import GoldenEvidence, GoldenItem, GoldenKind, ItemScore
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


def _grounded(
    *,
    item_id: str = "apple-net-income",
    company: str = "apple",
    sections: tuple[str, ...] = ("fs_income", "item_8"),
    needles: tuple[str, ...] = ("132,175",),
    answer_needles: tuple[str, ...] = (),
) -> GoldenItem:
    return GoldenItem(
        id=item_id,
        question="net income",
        kind=GoldenKind.GROUNDED,
        evidence=(
            GoldenEvidence(
                company=company,
                expected_section_ids=sections,
                must_contain=needles,
            ),
        ),
        answer_must_contain=answer_needles,
    )


def test_golden_file_loads() -> None:
    items = load_golden(GOLDEN_PATH)
    assert len(items) >= 36
    ids = {item.id for item in items}
    kinds = {item.kind for item in items}
    companies = {company for item in items for company in item.companies}
    assert "apple-net-income" in ids
    assert "nvidia-data-center" in ids
    assert "microsoft-ai-risk" in ids
    assert "oracle-net-income" in ids
    assert "tesla-revenue" in ids
    assert "intel-foundry-risk" in ids
    assert "salesforce-agentforce-risk" in ids
    assert "netflix-revenue" in ids
    assert "apple-operating-cash" in ids
    assert "compare-apple-microsoft-revenue" in ids
    assert "refuse-apple-share-price" in ids
    assert kinds == {GoldenKind.GROUNDED, GoldenKind.COMPARE, GoldenKind.REFUSE}
    assert {"tesla", "intel", "salesforce", "amd", "netflix", "adobe", "paypal"} <= companies


def test_golden_needles_are_in_real_filings() -> None:
    items = load_golden(GOLDEN_PATH)
    blueprint = load_blueprint(BLUEPRINT_PATH)
    paths = {p.parts[-3]: p for p in list_filing_paths(FILINGS_10K_DIR)}
    if not paths:
        pytest.fail(
            "Download data with uv run python scripts/download_10k.py before running the tests"
        )

    parsed_cache: dict[str, str] = {}
    for item in items:
        if item.kind is GoldenKind.REFUSE:
            continue
        for block in item.evidence:
            key = resolve_company_key(block.company)
            if key not in paths:
                pytest.fail(f"No local filing for {block.company}")
            if key not in parsed_cache:
                parsed = parse_filing(paths[key], blueprint)
                parsed_cache[key] = "\n".join(section.text for section in parsed.sections)
            blob = parsed_cache[key]
            for needle in block.must_contain:
                assert needle in blob, f"{item.id}: {needle!r} not in {key} filing text"


def test_retrieval_hit_requires_company_section_and_text() -> None:
    item = _grounded()
    assert retrieval_hit(item, [_chunk()])
    assert retrieval_hit(item, [_chunk(section_id="item_9a")])
    assert not retrieval_hit(item, [])
    assert not retrieval_hit(item, [_chunk(company_key="nvidia")])
    assert not retrieval_hit(item, [_chunk(text="Net income was higher.")])

    section_only = _grounded(
        item_id="section-only",
        sections=("item_1a",),
        needles=(),
    )
    assert retrieval_hit(section_only, [_chunk(section_id="item_1a", text="Risks.")])
    assert not retrieval_hit(section_only, [_chunk()])


def test_compare_retrieval_requires_each_company() -> None:
    item = GoldenItem(
        id="compare-apple-microsoft-revenue",
        question="compare revenue",
        kind=GoldenKind.COMPARE,
        evidence=(
            GoldenEvidence("apple", ("fs_income",), ("478,834",)),
            GoldenEvidence("microsoft", ("fs_income",), ("331,839",)),
        ),
        answer_must_contain=("478,834", "331,839"),
    )
    hits = {
        "apple": [_chunk(text="Total net sales 478,834")],
        "microsoft": [_chunk(company_key="microsoft", text="Total revenue 331,839")],
    }
    assert compare_retrieval_hit(item, hits)
    hits["microsoft"] = [_chunk(company_key="microsoft", text="Total revenue higher")]
    assert not compare_retrieval_hit(item, hits)


def test_answer_matches_requires_expected_figures() -> None:
    item = _grounded(answer_needles=("132,175",))
    hit = _chunk()
    matched = AskResult(
        question="q",
        answer="Apple reported net income of 132,175. [1]",
        support=AnswerSupport.GROUNDED,
        citations=(),
        retrieved=(hit,),
        company_key="apple",
        model="fake",
    )
    missed = AskResult(
        question="q",
        answer="Apple reported higher net income. [1]",
        support=AnswerSupport.GROUNDED,
        citations=(),
        retrieved=(hit,),
        company_key="apple",
        model="fake",
    )
    assert answer_matches(item, matched)
    assert not answer_matches(item, missed)
    assert answer_matches(_grounded(), matched) is None


def test_refuse_correct_accepts_hedge_and_rejects_grounded_guess() -> None:
    hit = _chunk()
    hedged = AskResult(
        question="share price",
        answer="I cannot answer from the retrieved 10-K text.",
        support=AnswerSupport.WEAK_EVIDENCE,
        citations=(),
        retrieved=(hit,),
        company_key="apple",
        model=None,
    )
    guessed = AskResult(
        question="share price",
        answer="Apple closed at $250. [1]",
        support=AnswerSupport.GROUNDED,
        citations=(),
        retrieved=(hit,),
        company_key="apple",
        model="fake",
    )
    missing = AskResult(
        question="share price",
        answer="The excerpts do not provide Apple's closing share price. [1]",
        support=AnswerSupport.GROUNDED,
        citations=(),
        retrieved=(hit,),
        company_key="apple",
        model="fake",
    )
    assert refuse_correct(hedged)
    assert refuse_correct(missing)
    assert not refuse_correct(guessed)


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
        snippet=hit.text,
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
                snippet="Net income $ 132,175",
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
            ItemScore("a", True, True, ("fs_income",), True, None),
            ItemScore("b", False, False, ("item_1",), False, None),
            ItemScore(
                "c",
                None,
                None,
                ("item_1",),
                None,
                True,
                GoldenKind.REFUSE,
            ),
        ]
    )
    assert report.retrieval_hit_rate == 0.5
    assert report.citation_presence_rate == 0.5
    assert report.answer_match_rate == 0.5
    assert report.refuse_rate == 1.0

    skipped = summarize([ItemScore("a", True, None, ("fs_income",))])
    assert skipped.citation_presence_rate is None
    assert skipped.answer_match_rate is None
    assert skipped.refuse_rate is None


def test_load_golden_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_golden(tmp_path / "missing.jsonl")
