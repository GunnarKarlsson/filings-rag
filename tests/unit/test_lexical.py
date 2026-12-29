"""BM25 tokenizer and FTS5 query builder."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator

import pytest

from filings_rag.blueprint.io import load_blueprint
from filings_rag.chunking import chunks_for_filing
from filings_rag.config import BLUEPRINT_PATH, FILINGS_10K_DIR, GOLDEN_PATH
from filings_rag.eval import load_golden
from filings_rag.parse import parse_filing
from filings_rag.retrieve.lexical import fts_match_query, normalize_lexical_text


@pytest.fixture(scope="module")
def apple_fts() -> Iterator[sqlite3.Connection]:
    path = next(FILINGS_10K_DIR.glob("apple/*/10k.htm"), None)
    if path is None:
        pytest.fail(
            "Download data with uv run python scripts/download_10k.py before running the tests"
        )
    blueprint = load_blueprint(BLUEPRINT_PATH)
    chunks = chunks_for_filing(parse_filing(path, blueprint), blueprint)
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE VIRTUAL TABLE chunk_fts USING fts5(raw UNINDEXED, text)")
    conn.executemany(
        "INSERT INTO chunk_fts(raw, text) VALUES (?, ?)",
        [(chunk.text, normalize_lexical_text(chunk.text)) for chunk in chunks],
    )
    yield conn
    conn.close()


def _search(conn: sqlite3.Connection, question: str) -> list[str]:
    rows = conn.execute(
        "SELECT raw FROM chunk_fts WHERE chunk_fts MATCH ? ORDER BY bm25(chunk_fts)",
        (fts_match_query(question),),
    )
    return [row[0] for row in rows]


def test_normalize_keeps_figures_and_drops_punctuation() -> None:
    text = "Apple’s net income | $132,175 | (60%) up 1.79 — “strong”"
    assert normalize_lexical_text(text) == "apple net income 132,175 60 up 1.79 strong"


def test_normalize_splits_commas_outside_figures() -> None:
    assert normalize_lexical_text("December 27, 2025: sales,net") == (
        "december 27 2025 sales net"
    )


def test_normalize_is_idempotent() -> None:
    once = normalize_lexical_text("Total: $45,183,036.5 in FY2026 (10-K)")
    assert normalize_lexical_text(once) == once


def test_comma_figure_becomes_quoted_phrase() -> None:
    assert fts_match_query("132,175") == '"132,175"'
    assert fts_match_query("$45,183,036") == '"45,183,036"'


def test_plain_word_stays_searchable() -> None:
    assert fts_match_query("Firefly") == '"firefly"'
    assert fts_match_query("Firefly™") == '"firefly"'


def test_question_terms_are_joined_with_or() -> None:
    assert fts_match_query("What net income did Apple report?") == (
        '"net" OR "income" OR "apple" OR "report"'
    )


def test_stopword_only_question_keeps_its_terms() -> None:
    assert fts_match_query("what is") == '"what" OR "is"'


@pytest.mark.parametrize("question", ["", "   ", '?!*()"^:-$%,_'])
def test_question_without_terms_yields_empty_query(question: str) -> None:
    assert fts_match_query(question) == ""


def test_comma_figure_matches_real_apple_chunks(apple_fts: sqlite3.Connection) -> None:
    hits = _search(apple_fts, "132,175")
    assert hits
    assert all("132,175" in text for text in hits)


def test_natural_question_matches_real_apple_chunks(
    apple_fts: sqlite3.Connection,
) -> None:
    assert _search(apple_fts, "What net income did Apple report in its 10-K?")


@pytest.mark.parametrize(
    "question",
    [
        'revenue, "unclosed',
        "text:revenue NEAR(net income) AND NOT ^sales*",
        "revenue - costs + (other) OR",
        "$100 60% 1,2,3 1.2.3 -- \\ /",
    ],
)
def test_operator_characters_do_not_break_fts5(
    apple_fts: sqlite3.Connection, question: str
) -> None:
    _search(apple_fts, question)


def test_golden_questions_are_valid_fts5(apple_fts: sqlite3.Connection) -> None:
    for item in load_golden(GOLDEN_PATH):
        assert fts_match_query(item.question), item.id
        _search(apple_fts, item.question)
