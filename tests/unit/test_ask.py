"""Ask path with a mocked Chat Completions client (real retrieve indexes)."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
from typer.testing import CliRunner

from filings_rag.cli import app
from filings_rag.config import (
    EMBEDDING_CACHE_DIR,
    QDRANT_PATH,
    MissingChatCompletionsConfig,
    chat_completions_api_key,
    chat_completions_api_url,
    chat_completions_model,
)
from filings_rag.embed import TextEmbedder
from filings_rag.generate import AnswerSupport, AskRun, ask
from filings_rag.generate.client import ChatCompletionsClient
from filings_rag.retrieve import infer_company_key, infer_company_keys, retrieve
from filings_rag.retrieve.model import RetrievedChunk


class FakeCompleter:
    model = "fake-completer"

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(messages)
        return self.reply


def test_infer_company_from_question() -> None:
    assert infer_company_key("What net income did Apple report?") == "apple"
    assert infer_company_key("NVIDIA data center revenue") == "nvidia"
    assert infer_company_key("Compare Apple and Microsoft revenue") is None
    assert infer_company_key("What was net income?") is None
    assert infer_company_keys("Compare Apple and Microsoft revenue") == (
        "apple",
        "microsoft",
    )
    assert infer_company_keys("What was net income?") == ()


def test_ask_uses_retrieved_chunks_and_keeps_valid_citations() -> None:
    if not QDRANT_PATH.exists():
        pytest.fail("Need indexed vectors; run filings-rag ingest")

    hits = retrieve(
        "net income",
        company="apple",
        top_k=5,
        embedder=TextEmbedder(cache_dir=EMBEDDING_CACHE_DIR),
    )
    if not hits:
        pytest.fail("Need Apple vectors; run filings-rag ingest --company apple")

    fake = FakeCompleter(
        "Apple reported **net income** in the filing [1]. Also see [99]."
    )
    result = ask(
        "What net income did Apple report in its 10-K filed in 2026?",
        company="apple",
        top_k=5,
        completer=fake,
        embedder=TextEmbedder(cache_dir=EMBEDDING_CACHE_DIR),
    )
    assert fake.calls
    assert result.support == AnswerSupport.GROUNDED
    assert result.company_key == "apple"
    assert "[1]" in result.answer
    assert "[99]" not in result.answer
    assert "**" not in result.answer
    assert "net income" in result.answer
    assert result.citations
    assert result.citations[0].citation_id == 1
    assert result.citations[0].company_key == "apple"
    retrieved_ids = {hit.chunk_id for hit in result.retrieved}
    assert result.citations[0].chunk_id in retrieved_ids
    cited = next(hit for hit in result.retrieved if hit.chunk_id == result.citations[0].chunk_id)
    assert result.citations[0].snippet
    assert result.citations[0].snippet.rstrip("…") in " ".join(cited.text.split())


def test_ask_section_filter_keeps_chunks_in_section() -> None:
    if not QDRANT_PATH.exists():
        pytest.fail("Need indexed vectors; run filings-rag ingest")

    fake = FakeCompleter("Apple reported net income in the income statement [1].")
    result = ask(
        "What net income did Apple report?",
        company="apple",
        section_id="fs_income",
        top_k=5,
        completer=fake,
        embedder=TextEmbedder(cache_dir=EMBEDDING_CACHE_DIR),
    )
    assert result.retrieved
    assert all(hit.section_id == "fs_income" for hit in result.retrieved)
    assert all(hit.company_key == "apple" for hit in result.retrieved)


def test_ask_model_override_is_recorded_on_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ask_module = importlib.import_module("filings_rag.generate.ask")
    monkeypatch.setattr(
        ask_module,
        "retrieve",
        lambda *args, **kwargs: [_hit("income", 0.80)],
    )
    fake = FakeCompleter("Apple reported net income of 132,175 [1].")
    result = ask(
        "What net income did Apple report?",
        company="apple",
        completer=fake,
        model="override-model",
    )
    assert result.support == AnswerSupport.GROUNDED
    assert result.model == "override-model"


def test_ask_dry_run_returns_chunks_without_api_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    if not QDRANT_PATH.exists():
        pytest.fail("Need indexed vectors; run filings-rag ingest")

    monkeypatch.delenv("CHAT_COMPLETIONS_API_KEY", raising=False)
    monkeypatch.delenv("CHAT_COMPLETIONS_API_URL", raising=False)
    monkeypatch.delenv("CHAT_COMPLETIONS_MODEL", raising=False)
    monkeypatch.setattr("filings_rag.config.PROJECT_ROOT", tmp_path)

    fake = FakeCompleter("This should not be called [1].")
    result = ask(
        "What net income did Apple report?",
        company="apple",
        completer=fake,
        embedder=TextEmbedder(cache_dir=EMBEDDING_CACHE_DIR),
        run=AskRun.RETRIEVE_ONLY,
    )
    assert fake.calls == []
    assert result.run == AskRun.RETRIEVE_ONLY
    assert result.retrieved
    assert all(hit.company_key == "apple" for hit in result.retrieved)
    assert result.citations == ()
    assert result.model is None


def test_cli_ask_dry_run_works_without_api_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("CHAT_COMPLETIONS_API_KEY", raising=False)
    monkeypatch.delenv("CHAT_COMPLETIONS_API_URL", raising=False)
    monkeypatch.delenv("CHAT_COMPLETIONS_MODEL", raising=False)
    monkeypatch.setattr("filings_rag.config.PROJECT_ROOT", tmp_path)
    result = CliRunner().invoke(
        app,
        [
            "ask",
            "What net income did Apple report?",
            "--company",
            "apple",
            "--dry-run",
        ],
    )
    assert result.exit_code == 0
    combined = (result.stdout or "") + (result.stderr or "")
    assert "CHAT_COMPLETIONS_API_KEY" not in combined
    assert "apple" in combined.lower()
    assert "score=" in combined


def test_ask_hedges_when_model_cites_nothing() -> None:
    fake = FakeCompleter("Apple made a lot of money last year.")
    result = ask(
        "What net income did Apple report?",
        company="apple",
        completer=fake,
        embedder=TextEmbedder(cache_dir=EMBEDDING_CACHE_DIR),
    )
    assert result.support == AnswerSupport.WEAK_EVIDENCE
    assert result.citations == ()
    assert "cite" in result.answer.lower()


def _hit(
    chunk_id: str,
    score: float,
    *,
    company_key: str = "apple",
    text: str = "Net income 132,175",
) -> RetrievedChunk:
    return RetrievedChunk(
        score=score,
        chunk_id=chunk_id,
        company_key=company_key,
        company_name=company_key.replace("_", " ").title(),
        accession_number="acc",
        section_id="fs_income",
        item="8",
        chunk_index=0,
        text=text,
        sec_url="https://www.sec.gov/example.htm",
        fiscal_year=2026,
    )


def test_ask_hedges_on_low_cosine_even_when_chunk_ranks_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ask_module = importlib.import_module("filings_rag.generate.ask")
    monkeypatch.setattr(
        ask_module,
        "retrieve",
        lambda *args, **kwargs: [_hit("weak", 0.20)],
    )
    fake = FakeCompleter("Apple reported net income of 132,175 [1].")
    result = ask("What net income did Apple report?", company="apple", completer=fake)
    assert fake.calls == []
    assert result.support == AnswerSupport.WEAK_EVIDENCE
    assert result.citations == ()


def test_ask_compare_question_retrieves_each_named_company(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ask_module = importlib.import_module("filings_rag.generate.ask")
    calls: list[str | None] = []

    def fake_retrieve(query: str, **kwargs: object) -> list[RetrievedChunk]:
        company = kwargs.get("company")
        calls.append(company if isinstance(company, str) else None)
        if company == "apple":
            return [_hit("apple-hit", 0.80, text="Total net sales 478,834")]
        if company == "microsoft":
            return [
                _hit(
                    "msft-hit",
                    0.78,
                    company_key="microsoft",
                    text="Total revenue 331,839",
                )
            ]
        return [_hit("unfiltered", 0.90, company_key="nvidia")]

    monkeypatch.setattr(ask_module, "retrieve", fake_retrieve)
    fake = FakeCompleter(
        "Apple reported 478,834 [1]. Microsoft reported 331,839 [2]."
    )
    result = ask(
        "What total net sales did Apple report, and what total revenue did Microsoft report?",
        completer=fake,
        run=AskRun.RETRIEVE_ONLY,
    )
    assert calls == ["apple", "microsoft"]
    assert [hit.company_key for hit in result.retrieved] == ["apple", "microsoft"]
    assert result.company_key is None
    assert fake.calls == []


def test_ask_single_company_question_still_filters_to_that_company(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ask_module = importlib.import_module("filings_rag.generate.ask")
    calls: list[str | None] = []

    def fake_retrieve(query: str, **kwargs: object) -> list[RetrievedChunk]:
        company = kwargs.get("company")
        calls.append(company if isinstance(company, str) else None)
        return [_hit("apple-hit", 0.80)]

    monkeypatch.setattr(ask_module, "retrieve", fake_retrieve)
    fake = FakeCompleter("Apple reported net income of 132,175 [1].")
    result = ask("What net income did Apple report?", completer=fake)
    assert calls == ["apple"]
    assert result.company_key == "apple"
    assert all(hit.company_key == "apple" for hit in result.retrieved)


def test_ask_company_flag_overrides_compare_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ask_module = importlib.import_module("filings_rag.generate.ask")
    calls: list[str | None] = []

    def fake_retrieve(query: str, **kwargs: object) -> list[RetrievedChunk]:
        company = kwargs.get("company")
        calls.append(company if isinstance(company, str) else None)
        return [_hit("apple-hit", 0.80)]

    monkeypatch.setattr(ask_module, "retrieve", fake_retrieve)
    fake = FakeCompleter("Apple reported net income of 132,175 [1].")
    result = ask(
        "What total net sales did Apple report, and what total revenue did Microsoft report?",
        company="apple",
        completer=fake,
    )
    assert calls == ["apple"]
    assert result.company_key == "apple"


def test_ask_tiny_budget_drops_lower_score_chunks_from_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ask_module = importlib.import_module("filings_rag.generate.ask")
    low = _hit("low", 0.50)
    high = _hit("high", 0.90)
    mid = _hit("mid", 0.70)
    low = RetrievedChunk(**{**low.__dict__, "text": "LOW_ONLY_TEXT " + ("a" * 80)})
    high = RetrievedChunk(**{**high.__dict__, "text": "HIGH_ONLY_TEXT " + ("b" * 80)})
    mid = RetrievedChunk(**{**mid.__dict__, "text": "MID_ONLY_TEXT " + ("c" * 80)})
    monkeypatch.setattr(
        ask_module,
        "retrieve",
        lambda *args, **kwargs: [low, high, mid],
    )
    fake = FakeCompleter("Apple reported net income of 132,175 [1].")
    result = ask(
        "What net income did Apple report?",
        company="apple",
        completer=fake,
        context_chars=80,
    )
    assert result.dropped_chunks == 2
    assert [hit.chunk_id for hit in result.retrieved] == ["high"]
    prompt = fake.calls[0][1]["content"]
    assert "HIGH_ONLY_TEXT" in prompt
    assert "LOW_ONLY_TEXT" not in prompt
    assert "MID_ONLY_TEXT" not in prompt


def test_ask_uses_cosine_not_rank_for_confidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ask_module = importlib.import_module("filings_rag.generate.ask")
    monkeypatch.setattr(
        ask_module,
        "retrieve",
        lambda *args, **kwargs: [_hit("weak", 0.20), _hit("strong", 0.80)],
    )
    fake = FakeCompleter("Apple reported net income of 132,175 [2].")
    result = ask("What net income did Apple report?", company="apple", completer=fake)
    assert result.support == AnswerSupport.GROUNDED
    assert result.citations[0].chunk_id == "strong"


def test_missing_api_key_blocks_client_not_retrieve(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("CHAT_COMPLETIONS_API_KEY", raising=False)
    empty = tmp_path / "empty.env"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setattr("filings_rag.config.PROJECT_ROOT", tmp_path)
    # load_dotenv reads PROJECT_ROOT / ".env"; point at a dir with no key file.
    with pytest.raises(MissingChatCompletionsConfig):
        chat_completions_api_key()

    hits = retrieve(
        "net income",
        company="apple",
        top_k=1,
        embedder=TextEmbedder(cache_dir=EMBEDDING_CACHE_DIR),
    )
    assert hits


def test_cli_ask_requires_key_when_unset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("CHAT_COMPLETIONS_API_KEY", raising=False)
    monkeypatch.delenv("CHAT_COMPLETIONS_API_URL", raising=False)
    monkeypatch.delenv("CHAT_COMPLETIONS_MODEL", raising=False)
    monkeypatch.setattr("filings_rag.config.PROJECT_ROOT", tmp_path)
    result = CliRunner().invoke(
        app,
        ["ask", "What net income did Apple report?", "--company", "apple"],
    )
    assert result.exit_code == 1
    combined = (result.stdout or "") + (result.stderr or "")
    assert "CHAT_COMPLETIONS_API_KEY" in combined


def test_client_reads_env_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHAT_COMPLETIONS_API_KEY", "test-key-not-real")
    monkeypatch.setenv(
        "CHAT_COMPLETIONS_API_URL",
        "https://example.test/v1/chat/completions",
    )
    monkeypatch.setenv("CHAT_COMPLETIONS_MODEL", "example-model")
    client = ChatCompletionsClient()
    assert client.api_key == "test-key-not-real"
    assert client.api_url == "https://example.test/v1/chat/completions"
    assert client.model == "example-model"
    assert chat_completions_api_url() == "https://example.test/v1/chat/completions"
    assert chat_completions_model() == "example-model"
