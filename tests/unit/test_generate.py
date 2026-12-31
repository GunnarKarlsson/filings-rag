"""Prompt, citation post-check, and hedge helpers (no live LLM)."""

from __future__ import annotations

from dataclasses import replace

from filings_rag.generate.ask import format_ask_result
from filings_rag.generate.citations import (
    citation_snippet,
    citations_from_hits,
    extract_citation_ids,
    strip_invalid_citations,
    valid_citation_ids,
)
from filings_rag.generate.model import AnswerSupport, AskResult
from filings_rag.generate.plaintext import to_plain_text
from filings_rag.generate.prompt import (
    build_messages,
    fit_hits_to_budget,
    format_excerpts,
)
from filings_rag.retrieve.model import RetrievedChunk


def _hit(n: int, *, text: str = "Net income was 100.") -> RetrievedChunk:
    return RetrievedChunk(
        score=0.8,
        chunk_id=f"apple:acc:fs_income:{n}",
        company_key="apple",
        company_name="Apple",
        accession_number="000032019326000026",
        section_id="fs_income",
        item="8",
        chunk_index=n,
        text=text,
        sec_url="https://www.sec.gov/example.htm",
        fiscal_year=2026,
    )


def test_tiny_budget_keeps_highest_score_chunk() -> None:
    hits = [
        _hit(0, text="low score chunk " + ("alpha " * 40)),
        _hit(1, text="high score chunk " + ("bravo " * 40)),
        _hit(2, text="mid score chunk " + ("charlie " * 40)),
    ]
    hits[0] = replace(hits[0], score=0.50)
    hits[1] = replace(hits[1], score=0.90)
    hits[2] = replace(hits[2], score=0.70)

    kept, dropped = fit_hits_to_budget(hits, max_chars=80)
    assert dropped == 2
    assert len(kept) == 1
    assert kept[0].chunk_id == hits[1].chunk_id
    prompt = build_messages("What was Apple net income?", kept)[1]["content"]
    assert "high score chunk" in prompt
    assert "low score chunk" not in prompt
    assert "mid score chunk" not in prompt


def test_budget_keeps_one_chunk_even_when_it_exceeds_limit() -> None:
    hits = [_hit(0, text="Net income 132,175 " + ("x" * 200))]
    kept, dropped = fit_hits_to_budget(hits, max_chars=20)
    assert dropped == 0
    assert kept == hits


def test_prompt_includes_numbered_excerpts_and_question() -> None:
    hits = [_hit(0, text="Total net sales 478,834"), _hit(1, text="Net income 132,175")]
    messages = build_messages("What was Apple net income?", hits)
    assert messages[0]["role"] == "system"
    assert "only the numbered excerpts" in messages[0]["content"].lower()
    assert "plain text" in messages[0]["content"].lower()
    user = messages[1]["content"]
    assert "What was Apple net income?" in user
    assert "[1]" in user and "[2]" in user
    assert "Net income 132,175" in user
    excerpts = format_excerpts(hits)
    assert "fs_income" in excerpts


def test_citation_ids_must_come_from_retrieved_set() -> None:
    answer = "Net income was 132,175 [1]. Ignore [9] and also [2]."
    assert extract_citation_ids(answer) == [1, 9, 2]
    assert valid_citation_ids(answer, hit_count=2) == [1, 2]
    cleaned = strip_invalid_citations(answer, hit_count=2)
    assert "[9]" not in cleaned
    assert "[1]" in cleaned and "[2]" in cleaned


def test_citations_from_hits_maps_ids() -> None:
    hits = (_hit(0), _hit(1, text="Net income 132,175 for fiscal 2026."))
    citations = citations_from_hits([2], hits)
    assert len(citations) == 1
    assert citations[0].citation_id == 2
    assert citations[0].chunk_id == hits[1].chunk_id
    assert citations[0].snippet == "Net income 132,175 for fiscal 2026."


def test_citation_snippet_is_a_short_prefix() -> None:
    text = "Net income 132,175. " + ("More filing text. " * 40)
    snippet = citation_snippet(text, limit=40)
    assert snippet.startswith("Net income 132,175.")
    assert snippet.endswith("…")
    assert len(snippet) <= 41


def test_format_ask_result_includes_citation_snippet() -> None:
    hits = (_hit(0, text="Total net sales 478,834"), _hit(1, text="Net income 132,175"))
    citations = citations_from_hits([2], hits)
    printed = format_ask_result(
        AskResult(
            question="What was Apple net income?",
            answer="Apple reported net income of 132,175 [2].",
            support=AnswerSupport.GROUNDED,
            citations=citations,
            retrieved=hits,
            company_key="apple",
            model="fake",
        )
    )
    assert "Citations:" in printed
    assert "fs_income" in printed
    assert "https://www.sec.gov/example.htm" in printed
    assert "Net income 132,175" in printed


def test_to_plain_text_strips_markdown_and_html() -> None:
    raw = (
        "NVIDIA reported net income of **$120,067 million** "
        "for the fiscal year ended January 25, 2026 [2][3]."
    )
    cleaned = to_plain_text(raw)
    assert "**" not in cleaned
    assert "$120,067 million" in cleaned
    assert "[2][3]" in cleaned
    assert to_plain_text("<b>Net income</b> was 100.") == "Net income was 100."
